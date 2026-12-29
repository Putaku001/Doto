pub mod dashboard;

use crate::brain::planner::{
    detect_final_exam_request, is_direct_sculpt_command, is_natural_learning_goal,
    normalize_spanish, slugify, Curriculum, FinalExamRequest,
};
use crate::brain::Brain;
use crate::core::bootstrap::{
    ensure_v35_runtime, inspect_runtime_dir, DEFAULT_RUNTIME_DIR, V35_RUNTIME_SPECS,
};
use crate::core::cloud_drive::{load_drive_config, DriveSyncClient, DriveSyncSummary, SyncMode};
use crate::core::engine_v35::{run_causal_learning_session, run_v35_smoke_test, V35LearnOptions};
use crate::core::imaginator::{
    AstLogicAdapter, ImaginationResult, ImaginatorConfig, ImaginatorEngine, Sdf3dAdapter,
    DEFAULT_LAB_ROOT,
};
use crate::core::logger;
use crate::core::mind::causal_graph::{ShardMergeReport, DEFAULT_CAUSAL_GRAPH_PATH};
use crate::core::mind::CausalGraph;
use crate::core::motor_3d::{
    BlenderAppLauncher, MotorAdapter3D, MotorBackend, MotorPracticeConfig, MotorPracticeReport,
    RealBlenderLauncher, TripleKillSwitch, ViewportCapturer, Win32MotorBackend,
    Win32ViewportCapturer,
};
use crate::core::senses::gpu_profile::detect_gpu_profile;
use crate::core::senses::vision_gpu::VisionGpuEngine;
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

const HELP_TEXT: &str = r#"Comandos de Doto Core.3.9.7-lab (0% LLM | Sentidos GPU | Mente Causal | Imaginador | Motor 3D | Navegacion UI)

  Navegacion autonoma en Blender con captura real y OCR
    explora ui "<app>" [--ciclos N] [--objetivo "<estado>"]
    explora ui "blender" --ciclos 25 --objetivo "sculpt_mode"
    Objetivos disponibles en Blender
      sculpt_mode, object_mode, edit_mode, image_editor, uv_editor, shader_editor
    El grafo se guarda en knowledge_lab/ui_graphs/blender.json.
    Para detener la exploracion usa Ctrl+C o mueve el raton.

  Control Motor Real 3D en Blender (aislado en knowledge_lab/, raton+teclado Win32 + vision en vivo, 0% LLM):
    practica 3d "<objetivo>" [--ciclos N] [--semilla S] [--referencia "<frente.png>"] [--referencia-perfil "<perfil.jpg>"]
      Usa PNG o JPG. Para cada vista sin referencia se genera una silueta canonica.
        practica 3d "cabeza y mandibula anime" --ciclos 6 --semilla 42
        practica 3d "cabeza anime" --referencia "mi frente.png" --referencia-perfil "mi perfil.jpg"
        (Kill-switch: Ctrl+C, esquina (0,0) o mover el raton manualmente)

  Imaginador Universal (experimental en knowledge_lab/, solo-lectura sobre knowledge/, 0% LLM):
    imagina 3d "<objetivo>" [--generaciones N] [--semilla S] [--sin-macros|--con-macros]
    imagina logic "<objetivo>" [--generaciones N] [--semilla S] [--sin-macros|--con-macros]
      Ejemplos (tambien funciona directo como subcomando `doto imagina ...` sin hidratar Drive):
        imagina 3d "busto organico simetrico" --generaciones 10 --semilla 42 --sin-macros
        imagina logic "formula de interpolacion lineal" --generaciones 12 --semilla 7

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
    imagina <3d|logic> ...       Subcomando directo aislado (solo-lectura, sin hidratar knowledge/ ni Drive)
    --setup                      Descarga/verifica runtime/ y sale
    --smoke-v35                  Smoke test v3.5 (0% LLM, GPU, runtime, dashboard en vivo, shard sync)
    --verbose                    Muestra logs tecnicos en consola ademas de logs/doto_v35.log
    --solo-estudio               Ejecuta aprendizaje causal sin tocar herramientas externas
    --ciclos N                   Limita los ciclos de la sesion actual
    --once "<comando>"           Ejecuta un comando directo y sale
"#;

/// Structured CLI parse error returned by the single unified command parser (`Core.3.6.3-lab`).
/// Any parse error aborts BEFORE `hydrate_on_boot()`, Drive sync, or any `knowledge/` write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliParseError {
    pub flag_or_token: String,
    pub message: String,
}

impl std::fmt::Display for CliParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "CliParseError ({}): {}",
            self.flag_or_token, self.message
        )
    }
}

impl std::error::Error for CliParseError {}

impl From<CliParseError> for String {
    fn from(err: CliParseError) -> Self {
        err.to_string()
    }
}

/// Effective resolved command intent consumed identically by BOTH the boot/hydration decision
/// and final command execution (eliminating dual-parser drift).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandKind {
    Empty,
    Imagina {
        tokens: Vec<String>,
    },
    Practica3d {
        tokens: Vec<String>,
    },
    ExploraUi {
        app_id: String,
        goal: Option<String>,
    },
    Ayuda,
    Setup,
    Estado,
    DriveLogin,
    DriveSync,
    Limpiar,
    Salir,
    ProductionLine {
        cleaned_cmd: String,
    },
}

/// Single authoritative parsed representation of CLI arguments or interactive REPL input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCommand {
    pub kind: CommandKind,
    pub effective_tokens: Vec<String>,
    pub study_only: bool,
    pub max_cycles: Option<usize>,
    pub verbose: bool,
    pub setup_only: bool,
    pub smoke_v35: bool,
    pub smoke_f3: bool,
    pub smoke_bridge: bool,
    pub smoke_v31: bool,
    pub smoke_v32: bool,
    pub smoke_v321: bool,
}

impl ParsedCommand {
    pub fn is_imagina(&self) -> bool {
        matches!(self.kind, CommandKind::Imagina { .. })
    }

    pub fn is_practica_3d(&self) -> bool {
        matches!(self.kind, CommandKind::Practica3d { .. })
    }

    pub fn is_explora_ui(&self) -> bool {
        matches!(self.kind, CommandKind::ExploraUi { .. })
    }

    pub fn is_isolated_lab_command(&self) -> bool {
        self.is_imagina() || self.is_practica_3d() || self.is_explora_ui()
    }

    pub fn requires_production_hydration(&self) -> bool {
        matches!(
            self.kind,
            CommandKind::DriveSync | CommandKind::Limpiar | CommandKind::ProductionLine { .. }
        )
    }

    pub fn cleaned_cmd(&self) -> String {
        self.effective_tokens.join(" ")
    }
}

/// Single unified parser for string inputs (REPL lines or `--once` payloads).
pub fn parse_effective_command(input: &str) -> Result<ParsedCommand, CliParseError> {
    let tokens = split_quoted_tokens(input)?;
    parse_effective_command_tokens(&tokens)
}

/// Single unified parser for argv slices OR tokenized REPL commands (`Core.3.6.3-lab`).
/// - Unwraps `--once`/`-c` recursively so nested/compound flags pass through the exact same rules.
/// - Strictly validates `--ciclos`/`--max-cycles` (rejecting missing, zero, or negative values like `-1`).
/// - Produces ONE `ParsedCommand` consumed both for boot isolation (`hydrate_on_boot` vs `lab_read_only`)
///   and for command execution.
pub fn parse_effective_command_tokens(
    raw_tokens: &[String],
) -> Result<ParsedCommand, CliParseError> {
    let mut effective_tokens: Vec<String> = Vec::new();
    let mut in_lab_subcmd = false;
    let mut study_only = false;
    let mut max_cycles = None;
    let mut repeated_cycles = false;
    let mut verbose = false;
    let mut startup_mode = None;

    let mut queue: Vec<String> = raw_tokens.to_vec();
    let mut i = 0usize;
    let mut expansions = 0usize;

    while i < queue.len() {
        let tok = queue[i].as_str();
        match tok {
            "--solo-estudio" | "--study-only" => {
                study_only = true;
                i += 1;
            }
            "--verbose" | "-v" => {
                verbose = true;
                i += 1;
            }
            "--referencia" | "--referencia-perfil"
                if in_lab_subcmd
                    && effective_tokens
                        .first()
                        .is_some_and(|word| normalize_spanish(word) == "practica") =>
            {
                // Keep the path next to its flag. A missing value cannot consume
                // a global option which would otherwise disappear from the queue.
                effective_tokens.push(tok.to_owned());
                if let Some(path) = queue.get(i + 1) {
                    effective_tokens.push(path.clone());
                }
                i += 2;
            }
            "--setup" | "--smoke-v35" | "--smoke-f3" | "--smoke-bridge" | "--smoke-v31"
            | "--smoke-v32" | "--smoke-v321"
                if effective_tokens.is_empty() || in_lab_subcmd =>
            {
                if startup_mode.is_some() {
                    return Err(CliParseError {
                        flag_or_token: tok.to_string(),
                        message: "Elige un solo modo de arranque".to_string(),
                    });
                }
                startup_mode = Some(tok.to_string());
                i += 1;
            }
            "--ciclos" | "--max-cycles" => {
                let flag = tok.to_string();
                let Some(val) = queue.get(i + 1) else {
                    return Err(CliParseError {
                        flag_or_token: flag.clone(),
                        message: format!("Falta un valor entero positivo despues de '{flag}'"),
                    });
                };
                match val.parse::<usize>() {
                    Ok(n) if n >= 1 => {
                        repeated_cycles |= max_cycles.replace(n).is_some();
                        i += 2;
                    }
                    _ => {
                        return Err(CliParseError {
                            flag_or_token: format!("{flag} {val}"),
                            message: format!(
                                "Valor invalido '{val}' para '{flag}': debe ser un entero positivo >= 1"
                            ),
                        });
                    }
                }
            }
            "--once" | "-c" if !in_lab_subcmd => {
                let flag = tok.to_string();
                let Some(inner) = queue.get(i + 1).cloned() else {
                    return Err(CliParseError {
                        flag_or_token: flag.clone(),
                        message: format!("Falta el comando despues de '{flag}'"),
                    });
                };
                expansions += 1;
                if expansions > 8 {
                    return Err(CliParseError {
                        flag_or_token: flag,
                        message: "Demasiados niveles anidados de --once/-c".to_string(),
                    });
                }
                let expanded = split_quoted_tokens(&inner)?;
                if expanded.is_empty() {
                    return Err(CliParseError {
                        flag_or_token: flag.clone(),
                        message: format!("Falta el comando despues de '{flag}'"),
                    });
                }
                queue.splice(i..=i + 1, expanded);
            }
            other if effective_tokens.is_empty() && other.starts_with('-') => {
                return Err(CliParseError {
                    flag_or_token: other.to_string(),
                    message: format!("Flag o argumento invalido antes del comando: '{other}'"),
                });
            }
            _ => {
                if (effective_tokens.is_empty()
                    && matches!(normalize_spanish(tok).as_str(), "imagina" | "explora"))
                    || (effective_tokens.len() == 1
                        && normalize_spanish(&effective_tokens[0]) == "practica"
                        && normalize_spanish(tok) == "3d")
                {
                    in_lab_subcmd = true;
                }
                effective_tokens.push(queue[i].clone());
                i += 1;
            }
        }
    }

    // An exclusive startup mode must never override an isolated command, including
    // when one or both were supplied inside a nested --once argument.
    let startup_mode = startup_mode.as_deref();
    if let Some(mode) = startup_mode {
        if let Some(command) = effective_tokens.first() {
            return Err(CliParseError {
                flag_or_token: mode.to_string(),
                message: format!("'{mode}' no se puede combinar con '{command}'"),
            });
        }
    }
    // Reject malformed exploration commands here, before the production fallback or any I/O.
    let kind = if effective_tokens
        .first()
        .is_some_and(|t| normalize_spanish(t) == "explora")
    {
        if repeated_cycles {
            return Err(CliParseError {
                flag_or_token: "--ciclos".into(),
                message: "Indica el numero de ciclos una sola vez para explorar la interfaz."
                    .into(),
            });
        }
        parse_explora_ui(&effective_tokens)?
    } else {
        let command = classify_effective_tokens(&effective_tokens);
        if let CommandKind::Practica3d { tokens } = &command {
            parse_practica_3d_tokens(tokens, max_cycles).map_err(|message| CliParseError {
                flag_or_token: "practica 3d".into(),
                message,
            })?;
        }
        command
    };
    Ok(ParsedCommand {
        kind,
        effective_tokens,
        study_only,
        max_cycles,
        verbose,
        setup_only: startup_mode == Some("--setup"),
        smoke_v35: startup_mode == Some("--smoke-v35"),
        smoke_f3: startup_mode == Some("--smoke-f3"),
        smoke_bridge: startup_mode == Some("--smoke-bridge"),
        smoke_v31: startup_mode == Some("--smoke-v31"),
        smoke_v32: startup_mode == Some("--smoke-v32"),
        smoke_v321: startup_mode == Some("--smoke-v321"),
    })
}

fn parse_explora_ui(tokens: &[String]) -> Result<CommandKind, CliParseError> {
    let usage = || CliParseError {
        flag_or_token: "explora ui".into(),
        message: r#"Usa explora ui "blender" [--ciclos N] [--objetivo "sculpt_mode"]"#.into(),
    };
    let [_, ui, app, options @ ..] = tokens else {
        return Err(usage());
    };
    if !ui.eq_ignore_ascii_case("ui") {
        return Err(usage());
    }
    // The Win32 backend locates Blender only. Never send input to a different app by default.
    let app_id = app.trim().to_ascii_lowercase();
    if app_id != "blender" {
        return Err(CliParseError {
            flag_or_token: "explora ui".into(),
            message: "Por ahora el adaptador de interfaz solo admite Blender.".into(),
        });
    }
    let goal = match options {
        [] => None,
        [flag, raw] if flag == "--objetivo" && !raw.trim().starts_with('-') => {
            let normalized = raw.trim().to_ascii_lowercase().replace([' ', '-', '_'], "");
            let mode = match normalized.as_str() {
                "sculptmode" => "sculpt_mode",
                "objectmode" => "object_mode",
                "editmode" => "edit_mode",
                "imageeditor" => "image_editor",
                "uveditor" => "uv_editor",
                "shadereditor" => "shader_editor",
                _ => return Err(usage()),
            };
            Some(mode.to_string())
        }
        _ => return Err(usage()),
    };
    Ok(CommandKind::ExploraUi { app_id, goal })
}

fn classify_effective_tokens(effective_tokens: &[String]) -> CommandKind {
    if effective_tokens.is_empty() {
        return CommandKind::Empty;
    }
    if normalize_spanish(&effective_tokens[0]) == "imagina" {
        return CommandKind::Imagina {
            tokens: effective_tokens.to_vec(),
        };
    }
    if effective_tokens.len() >= 2
        && normalize_spanish(&effective_tokens[0]) == "practica"
        && normalize_spanish(&effective_tokens[1]) == "3d"
    {
        return CommandKind::Practica3d {
            tokens: effective_tokens.to_vec(),
        };
    }
    let cleaned_cmd = effective_tokens.join(" ");
    let norm = normalize_spanish(&cleaned_cmd);
    match norm.as_str() {
        "ayuda" | "help" => CommandKind::Ayuda,
        "setup" | "bootstrap" => CommandKind::Setup,
        "estado" | "status" | "grafo" => CommandKind::Estado,
        "drive login" | "login drive" => CommandKind::DriveLogin,
        "drive status" | "drive sync" | "sync" => CommandKind::DriveSync,
        "limpiar" | "clean" => CommandKind::Limpiar,
        "salir" | "exit" | "quit" => CommandKind::Salir,
        _ => CommandKind::ProductionLine { cleaned_cmd },
    }
}

/// Testable single-entry boot gate verifying that parse errors and `imagina` commands NEVER
/// trigger `hydrate_on_boot()` or touch production `knowledge/`.
#[derive(Debug, PartialEq, Eq)]
pub enum BootDecision {
    LabReadOnlyExecuted,
    ReadOnlyUtility,
    RequiresProductionHydration,
}

pub fn evaluate_boot_and_run_lab_if_applicable(
    argv: &[String],
    prod_knowledge_dir: &Path,
    lab_root: &Path,
    node_id: &str,
) -> Result<BootDecision, String> {
    let parsed = parse_effective_command_tokens(argv).map_err(|e| e.to_string())?;
    match &parsed.kind {
        CommandKind::Imagina { tokens } => {
            run_imagina_cli_isolated(tokens, prod_knowledge_dir, lab_root, node_id)?;
            Ok(BootDecision::LabReadOnlyExecuted)
        }
        CommandKind::Practica3d { tokens } => {
            crate::core::imaginator::assert_strict_lab_path(lab_root).map_err(|e| e.to_string())?;
            let (stop_flag, in_active_loop) = install_stop_handler()?;
            run_practica_3d_cli_isolated(
                tokens,
                parsed.max_cycles,
                &stop_flag,
                &in_active_loop,
                lab_root,
                node_id,
            )?;
            Ok(BootDecision::LabReadOnlyExecuted)
        }
        CommandKind::ExploraUi { app_id, goal } => {
            crate::core::imaginator::assert_strict_lab_path(lab_root).map_err(|e| e.to_string())?;
            let (stop_flag, in_active_loop) = install_stop_handler()?;
            run_explora_ui_cli_isolated(
                app_id,
                goal.as_deref(),
                parsed.max_cycles,
                &stop_flag,
                &in_active_loop,
                lab_root,
            )?;
            Ok(BootDecision::LabReadOnlyExecuted)
        }
        CommandKind::Empty
        | CommandKind::Ayuda
        | CommandKind::Setup
        | CommandKind::Estado
        | CommandKind::DriveLogin
        | CommandKind::Salir => Ok(BootDecision::ReadOnlyUtility),
        CommandKind::DriveSync | CommandKind::Limpiar | CommandKind::ProductionLine { .. } => {
            Ok(BootDecision::RequiresProductionHydration)
        }
    }
}

/// Handles a `drive login` attempt in session WITHOUT ever wiping local disk nodes:
/// - If OAuth fails OR remote reconnect fails, preserves/loads local nodes read-only (`local_loaded = true`)
///   and locks destructive writes (`hydrated = false`, `write_enabled = false`), keeping `estado` accurate.
pub fn handle_session_drive_login_outcome(
    drive: &DriveSyncClient,
    causal_graph: &mut CausalGraph,
    primary_graph_path: &Path,
    oauth_outcome: Result<(), String>,
    production_hydrated: &mut bool,
) -> Result<DriveSyncSummary, String> {
    if let Err(err) = oauth_outcome {
        causal_graph.ensure_local_read_only_loaded(
            primary_graph_path,
            Some(&drive.config.local_shards_dir),
        );
        causal_graph.set_remote_synced(false);
        causal_graph.set_read_only(true);
        *production_hydrated = false;
        return Err(err);
    }

    match drive.reconnect_after_login(causal_graph, primary_graph_path) {
        Ok(sync) => {
            if sync.mode == SyncMode::DriveSynced {
                *production_hydrated = true;
            } else {
                causal_graph.ensure_local_read_only_loaded(
                    primary_graph_path,
                    Some(&drive.config.local_shards_dir),
                );
                causal_graph.set_remote_synced(false);
                *production_hydrated = false;
            }
            Ok(sync)
        }
        Err(err) => {
            causal_graph.ensure_local_read_only_loaded(
                primary_graph_path,
                Some(&drive.config.local_shards_dir),
            );
            causal_graph.set_remote_synced(false);
            causal_graph.set_read_only(true);
            *production_hydrated = false;
            Err(err)
        }
    }
}

/// Never start the motor without a working Ctrl+C handler. An active loop must
/// unwind normally so that the input guards release held keys and buttons.
fn install_stop_handler() -> Result<(Arc<AtomicBool>, Arc<AtomicBool>), String> {
    let stop_flag = Arc::new(AtomicBool::new(false));
    let in_active_loop = Arc::new(AtomicBool::new(false));
    let stop_ref = Arc::clone(&stop_flag);
    let loop_ref = Arc::clone(&in_active_loop);
    ctrlc::set_handler(move || {
        stop_ref.store(true, Ordering::SeqCst);
        if !loop_ref.load(Ordering::SeqCst) {
            println!("\nSaliendo de Doto limpiamente...");
            std::process::exit(0);
        }
        println!("\n[Ctrl+C] Deteniendo la actividad en curso...");
    })
    .map_err(|e| format!("No se pudo activar la interrupcion con Ctrl+C. {e}"))?;
    Ok((stop_flag, in_active_loop))
}

pub fn run() -> Result<(), String> {
    // Core.3.6.3-lab Single Unified Parser:
    // Parse argv ONCE into `ParsedCommand`. Any parse error (e.g. `--ciclos -1`) OR `imagina`
    // command aborts/runs strictly BEFORE `hydrate_on_boot()`, Drive sync, or any `knowledge/` write!
    let raw_argv: Vec<String> = env::args().skip(1).collect();
    let mut parsed_cli = parse_effective_command_tokens(&raw_argv).map_err(|e| e.to_string())?;
    if parsed_cli.max_cycles.is_none() {
        if let Ok(raw) = env::var("DOTO_MAX_CYCLES") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n > 0 {
                    parsed_cli.max_cycles = Some(n);
                }
            }
        }
    }
    logger::set_verbose(parsed_cli.verbose);

    let (stop_flag, in_active_loop) = install_stop_handler()?;

    if parsed_cli.setup_only || matches!(parsed_cli.kind, CommandKind::Setup) {
        return run_setup_command();
    }

    if parsed_cli.smoke_v35 {
        return run_v35_smoke_test();
    }

    // Read-only / lab commands decided directly from the EXACT SAME `ParsedCommand` BEFORE `hydrate_on_boot()`!
    match &parsed_cli.kind {
        CommandKind::ExploraUi { app_id, goal } => {
            return run_explora_ui_cli_isolated(
                app_id,
                goal.as_deref(),
                parsed_cli.max_cycles,
                &stop_flag,
                &in_active_loop,
                Path::new(DEFAULT_LAB_ROOT),
            );
        }
        CommandKind::Imagina { tokens } => {
            let node_id = load_drive_config(Path::new(".env")).node_id;
            run_imagina_cli_isolated(
                tokens,
                Path::new("knowledge"),
                Path::new(DEFAULT_LAB_ROOT),
                &node_id,
            )?;
            return Ok(());
        }
        CommandKind::Practica3d { tokens } => {
            let node_id = load_drive_config(Path::new(".env")).node_id;
            run_practica_3d_cli_isolated(
                tokens,
                parsed_cli.max_cycles,
                &stop_flag,
                &in_active_loop,
                Path::new(DEFAULT_LAB_ROOT),
                &node_id,
            )?;
            return Ok(());
        }
        CommandKind::Ayuda => {
            println!("{HELP_TEXT}");
            return Ok(());
        }
        CommandKind::Salir => {
            return Ok(());
        }
        CommandKind::Estado => {
            let drive = DriveSyncClient::from_default_env()?;
            let primary_graph_path = PathBuf::from(DEFAULT_CAUSAL_GRAPH_PATH);
            let ro_graph = CausalGraph::load_read_only(
                &primary_graph_path,
                Some(&drive.config.local_shards_dir),
            );
            let store = KnowledgeStore::open_default()?;
            print_causal_status(&ro_graph, &drive, &store);
            return Ok(());
        }
        _ => {}
    }

    let kill_switch = KillSwitch::new(Arc::clone(&stop_flag));
    let eyes = Eyes::default();
    let hands = Hands::new(kill_switch.clone());
    let bridge = BlenderBridge::from_env(kill_switch.clone());

    if parsed_cli.smoke_v321 {
        return sculptor::run_v321_smoke_test(&eyes, &bridge, &kill_switch).map(|_| ());
    }
    if parsed_cli.smoke_v32 {
        return sculptor::run_v32_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if parsed_cli.smoke_v31 {
        return sculptor::run_v31_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if parsed_cli.smoke_bridge {
        return sculptor::run_bridge_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if parsed_cli.smoke_f3 {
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
    let curriculum = Curriculum::load_or_default(Path::new("config/curriculum.json"));
    // Optional legacy Brain struct instantiated lazily without ever requiring llama-server online
    let legacy_brain = Brain::from_env()?;

    // Direct one-shot `drive login` (without wiping local nodes on failure!)
    if matches!(parsed_cli.kind, CommandKind::DriveLogin) {
        let mut causal_graph =
            CausalGraph::load_read_only(&primary_graph_path, Some(&drive.config.local_shards_dir));
        let mut hydrated = false;
        let oauth_outcome = drive.interactive_oauth_login().map(|_| ());
        let sync = handle_session_drive_login_outcome(
            &drive,
            &mut causal_graph,
            &primary_graph_path,
            oauth_outcome,
            &mut hydrated,
        )?;
        println!("Google Drive reconexion ({:?}): {}", sync.mode, sync.note);
        return Ok(());
    }

    // Non-empty production one-shot command: hydrate production and execute the EXACT SAME `ParsedCommand`!
    if parsed_cli.requires_production_hydration() {
        let mut causal_graph = CausalGraph::new();
        let initial_sync = drive.hydrate_on_boot(&mut causal_graph, &primary_graph_path)?;
        let mut store = KnowledgeStore::open_default()?;
        print_startup_banner(
            &senses,
            &drive,
            &initial_sync,
            &causal_graph,
            &eyes,
            &bridge,
            &store,
        );
        handle_parsed_command(
            &parsed_cli,
            &mut senses,
            &mut causal_graph,
            &drive,
            &legacy_brain,
            &eyes,
            &hands,
            &bridge,
            &mut store,
            &curriculum,
            parsed_cli.study_only,
            parsed_cli.max_cycles,
            &in_active_loop,
            &kill_switch,
        )?;
        return Ok(());
    }

    // Core.3.6.3-lab Interactive Session Isolation:
    // Start in STRICT READ-ONLY mode (`CausalGraph::load_read_only`) BEFORE calling `hydrate_on_boot()`!
    let mut causal_graph =
        CausalGraph::load_read_only(&primary_graph_path, Some(&drive.config.local_shards_dir));
    let mut production_hydrated = false;
    let mut store_opt: Option<KnowledgeStore> = None;
    let banner_store = KnowledgeStore::open_default()?;
    let initial_sync = DriveSyncSummary {
        mode: SyncMode::LocalOnly,
        node_id: drive.config.node_id.clone(),
        local_shard_path: drive.config.own_local_shard_path(),
        merged_shards: 0,
        merge_report: ShardMergeReport::default(),
        pushed_remote: false,
        note: "Solo lectura inicial. Drive y produccion se activan al solicitar un comando de produccion."
            .to_string(),
    };

    print_startup_banner(
        &senses,
        &drive,
        &initial_sync,
        &causal_graph,
        &eyes,
        &bridge,
        &banner_store,
    );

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

        kill_switch.reset();

        // Single Unified Parser: parse ONCE -> decide boot/hydration AND execute from that exact `ParsedCommand`!
        let parsed = match parse_effective_command(trimmed) {
            Ok(p) => p,
            Err(err) => {
                eprintln!("Error: {err}");
                continue;
            }
        };

        match &parsed.kind {
            CommandKind::Empty => continue,
            CommandKind::Salir => {
                if production_hydrated && causal_graph.is_hydrated() && !causal_graph.is_read_only()
                {
                    if !causal_graph.is_empty() {
                        let _ = drive.sync_bidirectional_with_primary(
                            &mut causal_graph,
                            Some(&primary_graph_path),
                        );
                    }
                    if let Some(ref mut st) = store_opt {
                        let _ = st.save_atomic();
                    }
                    println!(
                        "Shard causal guardado en {} ({} nodos). Hasta pronto.",
                        drive.config.own_local_shard_path().display(),
                        causal_graph.len()
                    );
                } else {
                    println!(
                        "Saliendo en modo solo-lectura (0 escrituras en knowledge/). Hasta pronto."
                    );
                }
                break;
            }
            CommandKind::Imagina { tokens } => {
                if let Err(err) = run_imagina_cli_isolated(
                    tokens,
                    Path::new("knowledge"),
                    Path::new(DEFAULT_LAB_ROOT),
                    &drive.config.node_id,
                ) {
                    eprintln!("Error: {err}");
                }
                continue;
            }
            CommandKind::Practica3d { tokens } => {
                if let Err(err) = run_practica_3d_cli_isolated(
                    tokens,
                    parsed.max_cycles.or(parsed_cli.max_cycles),
                    &stop_flag,
                    &in_active_loop,
                    Path::new(DEFAULT_LAB_ROOT),
                    &drive.config.node_id,
                ) {
                    eprintln!("Error: {err}");
                }
                continue;
            }
            CommandKind::ExploraUi { app_id, goal } => {
                if let Err(err) = run_explora_ui_cli_isolated(
                    app_id,
                    goal.as_deref(),
                    parsed.max_cycles.or(parsed_cli.max_cycles),
                    &stop_flag,
                    &in_active_loop,
                    Path::new(DEFAULT_LAB_ROOT),
                ) {
                    eprintln!("Error: {err}");
                }
                continue;
            }
            CommandKind::Ayuda => {
                println!("{HELP_TEXT}");
                continue;
            }
            CommandKind::Setup => {
                if let Err(err) = run_setup_command() {
                    eprintln!("Error: {err}");
                }
                continue;
            }
            CommandKind::Estado => {
                if !production_hydrated {
                    causal_graph.ensure_local_read_only_loaded(
                        &primary_graph_path,
                        Some(&drive.config.local_shards_dir),
                    );
                }
                let st_ref = store_opt.as_ref().unwrap_or(&banner_store);
                print_causal_status(&causal_graph, &drive, st_ref);
                continue;
            }
            CommandKind::DriveLogin => {
                let oauth_outcome = drive.interactive_oauth_login().map(|_| ());
                match handle_session_drive_login_outcome(
                    &drive,
                    &mut causal_graph,
                    &primary_graph_path,
                    oauth_outcome,
                    &mut production_hydrated,
                ) {
                    Ok(sync) => {
                        println!("Google Drive reconexion ({:?}): {}", sync.mode, sync.note)
                    }
                    Err(err) => eprintln!("Error: {err}"),
                }
                continue;
            }
            CommandKind::DriveSync | CommandKind::Limpiar | CommandKind::ProductionLine { .. } => {}
        }

        // First write-capable production command in session -> hydrate additively WITHOUT wiping local nodes.
        if !production_hydrated {
            causal_graph.set_read_only(false);
            match drive.hydrate_on_boot(&mut causal_graph, &primary_graph_path) {
                Ok(boot_sync) => {
                    logger::log_info(
                        "cli",
                        &format!(
                            "Hidratacion produccion activada: {:?} ({})",
                            boot_sync.mode, boot_sync.note
                        ),
                    );
                    production_hydrated = true;
                }
                Err(err) => {
                    causal_graph.ensure_local_read_only_loaded(
                        &primary_graph_path,
                        Some(&drive.config.local_shards_dir),
                    );
                    causal_graph.set_remote_synced(false);
                    eprintln!("Error hidratando produccion: {err}");
                    continue;
                }
            }
        }
        if store_opt.is_none() {
            match KnowledgeStore::open_default() {
                Ok(s) => store_opt = Some(s),
                Err(err) => {
                    eprintln!("Error cargando KnowledgeStore: {err}");
                    continue;
                }
            }
        }

        if let Err(err) = handle_parsed_command(
            &parsed,
            &mut senses,
            &mut causal_graph,
            &drive,
            &legacy_brain,
            &eyes,
            &hands,
            &bridge,
            store_opt.as_mut().expect("store inicializado"),
            &curriculum,
            parsed_cli.study_only,
            parsed_cli.max_cycles,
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
        if senses.vision.has_onnx_vision() {
            "OK"
        } else {
            "CPU"
        },
        if senses.vision.has_onnx_ocr() {
            "OK"
        } else {
            "base"
        },
        if senses.audio.is_onnx_ready() {
            "OK"
        } else {
            "base"
        },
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
        println!(
            "  V.Art    : Blender IPC ACTIVO en {} | memoria fallos: {}",
            bridge.endpoint(),
            err_mem_count
        );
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

/// Executes an already-parsed [`ParsedCommand`] directly (ZERO re-parsing of CLI flags).
#[allow(clippy::too_many_arguments)]
fn handle_parsed_command(
    parsed: &ParsedCommand,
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
    let study_only = default_study_only || parsed.study_only;
    let max_cycles = parsed.max_cycles.or(default_max_cycles);

    match &parsed.kind {
        CommandKind::Empty | CommandKind::Salir => Ok(()),
        CommandKind::Ayuda => {
            println!("{HELP_TEXT}");
            Ok(())
        }
        CommandKind::Setup => run_setup_command(),
        CommandKind::Imagina { tokens } => {
            let mut ro_graph = causal_graph.clone();
            ro_graph.set_read_only(true);
            handle_imagina(
                parse_imagina_tokens(tokens)?,
                &ro_graph,
                Path::new(DEFAULT_LAB_ROOT),
                &drive.config.node_id,
            )?;
            Ok(())
        }
        CommandKind::Practica3d { tokens } => {
            let stop_flag = kill_switch.stop_flag();
            run_practica_3d_cli_isolated(
                tokens,
                max_cycles,
                &stop_flag,
                in_active_loop,
                Path::new(DEFAULT_LAB_ROOT),
                &drive.config.node_id,
            )?;
            Ok(())
        }
        CommandKind::ExploraUi { app_id, goal } => run_explora_ui_cli_isolated(
            app_id,
            goal.as_deref(),
            max_cycles,
            &kill_switch.stop_flag(),
            in_active_loop,
            Path::new(DEFAULT_LAB_ROOT),
        ),
        CommandKind::DriveLogin => {
            let mut dummy_hydrated = causal_graph.is_hydrated();
            let oauth_outcome = drive.interactive_oauth_login().map(|_| ());
            let sync = handle_session_drive_login_outcome(
                drive,
                causal_graph,
                Path::new(DEFAULT_CAUSAL_GRAPH_PATH),
                oauth_outcome,
                &mut dummy_hydrated,
            )?;
            println!("Google Drive reconexion ({:?}): {}", sync.mode, sync.note);
            Ok(())
        }
        CommandKind::DriveSync => {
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
            Ok(())
        }
        CommandKind::Estado => {
            print_causal_status(causal_graph, drive, store);
            Ok(())
        }
        CommandKind::Limpiar => {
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
            Ok(())
        }
        CommandKind::ProductionLine { cleaned_cmd } => {
            let (without_refs, multi_ref_manifest) = extract_multi_ref_from_command(cleaned_cmd)?;
            let norm = normalize_spanish(&without_refs);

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
            if let Some(req) = parse_direct_sculpt_or_prueba(&without_refs, &norm) {
                in_active_loop.store(true, Ordering::SeqCst);
                let mut engine = LearningEngine::new(legacy_brain, eyes, hands, bridge, store)?;
                let res = engine
                    .run_final_exam_with_refs(&req, multi_ref_manifest.as_ref())
                    .map(|_| ());
                in_active_loop.store(false, Ordering::SeqCst);
                return res;
            }

            // Domain-agnostic Core v3.5 Causal Learning (0% LLM, Live GPU Senses + Dashboard + Drive Sync)
            if norm == "aprender" || is_natural_learning_goal(&without_refs) {
                let goal = if norm == "aprender" {
                    "aprende hardware de pc".to_string()
                } else {
                    without_refs.clone()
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
                without_refs
            );
            Ok(())
        }
    }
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

pub fn format_causal_status(
    graph: &CausalGraph,
    drive: &DriveSyncClient,
    store: &KnowledgeStore,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "============= GRAFO CAUSAL AUDITABLE DOTO ({CORE_VERSION}) ============="
    );
    let _ = writeln!(
        out,
        "Nodo local    : {} -> {}",
        drive.config.node_id,
        drive.config.own_local_shard_path().display()
    );
    let _ = writeln!(
        out,
        "Estado memoria: local_loaded={} | write_enabled={} | read_only={}",
        graph.is_local_loaded(),
        graph.is_write_enabled(),
        graph.is_read_only()
    );
    let _ = writeln!(
        out,
        "Conceptos     : {} nodos causales verificables (JSONL)",
        graph.len()
    );
    let topics = graph.topics();
    if topics.is_empty() {
        let _ = writeln!(out, "Sin conceptos aun. Prueba: aprende hardware de pc");
    } else {
        for topic in topics {
            let prog = graph.topic_progress(&topic);
            let _ = writeln!(
                out,
                "\n  [{}] {:.1}% {}",
                prog.topic,
                prog.overall_pct,
                prog.trend.symbol()
            );
            for sub in &prog.subtopics {
                let _ = writeln!(
                    out,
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
        let _ = writeln!(
            out,
            "\nMemoria V.Art : {} temas ({:.1}% global) en {}",
            store.doc.topics.len(),
            store.doc.overall_mastery_pct,
            store.knowledge_path().display()
        );
    }
    let _ = writeln!(
        out,
        "============================================================"
    );
    let _ = writeln!(out);
    out
}

fn print_causal_status(graph: &CausalGraph, drive: &DriveSyncClient, store: &KnowledgeStore) {
    print!("{}", format_causal_status(graph, drive, store));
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

#[derive(Debug, PartialEq, Eq)]
struct ParsedImaginaCmd {
    domain: String,
    goal: String,
    generations: usize,
    seed: u64,
    use_saved_macros: bool,
}

#[cfg(test)]
fn parse_imagina_command(raw: &str) -> Result<ParsedImaginaCmd, String> {
    parse_imagina_tokens(&split_quoted_tokens(raw)?)
}

fn parse_imagina_tokens(tokens: &[String]) -> Result<ParsedImaginaCmd, String> {
    if tokens.len() < 3 {
        return Err(
            "Uso: imagina <3d|logic> \"<objetivo>\" [--generaciones N] [--semilla S] [--sin-macros|--con-macros]"
                .to_string(),
        );
    }
    let domain = tokens[1].trim().to_ascii_lowercase();
    if !matches!(
        domain.as_str(),
        "3d" | "sdf" | "sdf_3d" | "logic" | "ast" | "ast_logic"
    ) {
        return Err(format!(
            "Dominio desconocido '{}'. Usa '3d' o 'logic' (ej: imagina 3d \"busto organico\").",
            tokens[1]
        ));
    }

    let mut generations = 12usize;
    let mut seed = 42u64;
    let mut use_saved_macros = false;
    let mut goal_parts = Vec::new();
    let mut i = 2usize;
    while i < tokens.len() {
        match tokens[i].as_str() {
            flag @ ("--generaciones" | "--generations" | "-g") => {
                let val = tokens
                    .get(i + 1)
                    .ok_or_else(|| format!("Falta un valor entero para '{flag}'"))?;
                generations = val
                    .parse::<usize>()
                    .map_err(|_| format!("Valor invalido para '{flag}': '{val}'"))?
                    .clamp(1, 200);
                i += 2;
                continue;
            }
            flag @ ("--semilla" | "--seed" | "-s") => {
                let val = tokens
                    .get(i + 1)
                    .ok_or_else(|| format!("Falta un valor entero para '{flag}'"))?;
                seed = val
                    .parse::<u64>()
                    .map_err(|_| format!("Valor invalido para '{flag}': '{val}'"))?;
                i += 2;
                continue;
            }
            "--sin-macros" | "--no-macros" => {
                use_saved_macros = false;
                i += 1;
                continue;
            }
            "--con-macros" | "--with-macros" => {
                use_saved_macros = true;
                i += 1;
                continue;
            }
            other => goal_parts.push(other.to_string()),
        }
        i += 1;
    }

    let goal = goal_parts.join(" ").trim().to_string();
    if goal.is_empty() {
        return Err(
            "Falta el objetivo. Ejemplo: imagina 3d \"busto estilizado\" --generaciones 10 --semilla 42"
                .to_string(),
        );
    }

    let normalized_domain = if matches!(domain.as_str(), "3d" | "sdf" | "sdf_3d") {
        "3d".to_string()
    } else {
        "logic".to_string()
    };

    Ok(ParsedImaginaCmd {
        domain: normalized_domain,
        goal,
        generations,
        seed,
        use_saved_macros,
    })
}

fn split_quoted_tokens(input: &str) -> Result<Vec<String>, CliParseError> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;

    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            // An apostrophe inside a word remains literal even in a single-quoted goal.
            Some('\'') if ch == '\'' && chars.peek().is_some_and(|c| c.is_alphanumeric()) => {
                cur.push(ch);
            }
            Some(q) if ch == q => {
                quote = None;
            }
            Some(_) => cur.push(ch),
            None if ch == '"' || (ch == '\'' && cur.is_empty()) => {
                quote = Some(ch);
            }
            None if ch.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            None => cur.push(ch),
        }
    }
    if let Some(open) = quote {
        return Err(CliParseError {
            flag_or_token: open.to_string(),
            message: "Comillas sin cerrar en el comando".to_string(),
        });
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Executes the `imagina` CLI workflow in STRICT READ-ONLY isolation over production `knowledge/`:
/// - Loads `prod_knowledge_dir/causal_graph.jsonl` via `CausalGraph::load_read_only` (`hydrated=false`, `read_only=true`).
/// - NEVER executes `hydrate_on_boot()`, NEVER accesses Google Drive, NEVER writes or creates files in `prod_knowledge_dir`.
/// - Persists all lab macros, shards, and exported `.obj`/`.rs`/`.gd` artifacts strictly inside `lab_root` (`knowledge_lab/`).
pub fn run_imagina_cli_isolated(
    tokens: &[String],
    prod_knowledge_dir: &Path,
    lab_root: &Path,
    node_id: &str,
) -> Result<ImaginationResult, String> {
    let parsed = parse_imagina_tokens(tokens)?;
    let primary_path = prod_knowledge_dir.join("causal_graph.jsonl");
    let shards_dir = prod_knowledge_dir.join("shards");
    let ro_graph = CausalGraph::load_read_only(&primary_path, Some(&shards_dir));
    debug_assert!(ro_graph.is_read_only());
    debug_assert!(!ro_graph.is_hydrated());
    handle_imagina(parsed, &ro_graph, lab_root, node_id)
}

fn handle_imagina(
    parsed: ParsedImaginaCmd,
    causal_graph: &CausalGraph,
    lab_root: &Path,
    node_id: &str,
) -> Result<ImaginationResult, String> {
    if !causal_graph.is_read_only() {
        return Err(
            "Read-Only Guard: handle_imagina exige un CausalGraph estrictamente solo-lectura."
                .to_string(),
        );
    }
    let cfg = ImaginatorConfig {
        seed: parsed.seed,
        generations: parsed.generations,
        budget_ms: None,
        use_saved_macros: parsed.use_saved_macros,
        lab_root: lab_root.to_path_buf(),
        node_id: format!("lab_{node_id}"),
        ..ImaginatorConfig::default()
    };
    let engine = ImaginatorEngine::new(cfg)?;

    println!(
        "[imaginator] Iniciando {} (modo solo-lectura) | dominio='{}' | objetivo='{}' | gens={} | semilla={} | macros_previas={} (CPU paralelo, 0% LLM)...",
        CORE_VERSION,
        parsed.domain,
        parsed.goal,
        parsed.generations,
        parsed.seed,
        parsed.use_saved_macros
    );

    let res = if parsed.domain == "3d" {
        let adapter = Sdf3dAdapter::default();
        engine.imagine(&adapter, causal_graph, &parsed.goal)?
    } else {
        let adapter = AstLogicAdapter;
        engine.imagine(&adapter, causal_graph, &parsed.goal)?
    };

    println!();
    println!("=============== IMAGINADOR UNIVERSAL ({CORE_VERSION}) ===============");
    println!("Dominio      : {}", res.domain);
    println!("Objetivo     : {}", res.goal);
    println!(
        "Ejecucion    : {} gens | {} expansiones MCTS | {} evaluaciones ({} validas) | {} ms | semilla {}",
        res.generations_completed,
        res.mcts_expansions,
        res.total_evaluations,
        res.valid_candidates,
        res.elapsed_ms,
        res.seed
    );
    println!(
        "Mejor fitness: {:.4} (novedad {:.2}) | genoma={} ({} nodos)",
        res.raw_score,
        res.novelty_score,
        res.best_genome.id,
        res.best_genome.nodes.len()
    );
    println!("Detalle      : {}", res.report.summary);
    if !res.report.metrics.is_empty() {
        let m_line: Vec<String> = res
            .report
            .metrics
            .iter()
            .map(|(k, v)| format!("{k}={v:.3}"))
            .collect();
        println!("Metricas     : {}", m_line.join(" | "));
    }
    println!(
        "Macros lab   : {} descubiertas ({}/macros.jsonl)",
        res.discovered_macros.len(),
        lab_root.display()
    );
    if let Some(ref p) = res.exported_artifact {
        println!("Artefacto    : {}", p.display());
    } else {
        println!("Artefacto    : (ninguno — ningun candidato supero validacion)");
    }
    if let Some(ref s) = res.lab_shard_path {
        println!("Shard lab    : {} (aislado de knowledge/)", s.display());
    }
    println!("====================================================================");
    println!();
    Ok(res)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPractica3d {
    pub goal: String,
    pub cycles: usize,
    pub seed: u64,
    pub reference: Option<PathBuf>,
    pub profile_reference: Option<PathBuf>,
}

/// Parse practice options without opening files or touching Blender.
pub fn parse_practica_3d_tokens(
    tokens: &[String],
    cycles_from_unified_parser: Option<usize>,
) -> Result<ParsedPractica3d, String> {
    if tokens.len() < 2
        || normalize_spanish(&tokens[0]) != "practica"
        || normalize_spanish(&tokens[1]) != "3d"
    {
        return Err(r#"Usa practica 3d "<objetivo>" [--ciclos N] [--semilla S] [--referencia "<frente.png>"] [--referencia-perfil "<perfil.jpg>"]"#.into());
    }

    let mut cycles = cycles_from_unified_parser.unwrap_or(8);
    let mut seed: u64 = 42;
    let mut reference = None;
    let mut profile_reference = None;
    let mut goal_parts: Vec<String> = Vec::new();
    let mut i = 2usize;

    while i < tokens.len() {
        let tok = tokens[i].as_str();
        match tok {
            "--referencia" | "--referencia-perfil" => {
                let slot = if tok == "--referencia" {
                    &mut reference
                } else {
                    &mut profile_reference
                };
                if slot.is_some() {
                    return Err(format!("Indica '{tok}' una sola vez."));
                }
                let Some(path) = tokens
                    .get(i + 1)
                    .filter(|v| !v.trim().is_empty() && !v.starts_with('-'))
                else {
                    return Err(format!("Falta la ruta PNG o JPG para '{tok}'."));
                };
                let path = PathBuf::from(path);
                if !path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| {
                        ["png", "jpg", "jpeg"]
                            .iter()
                            .any(|kind| ext.eq_ignore_ascii_case(kind))
                    })
                {
                    return Err(format!("Se requiere una imagen PNG o JPG para '{tok}'."));
                }
                *slot = Some(path);
                i += 2;
            }
            "--semilla" | "--seed" | "-s" => {
                let Some(val) = tokens.get(i + 1) else {
                    return Err(format!(
                        "Falta un valor entero para '{tok}' en `practica 3d`"
                    ));
                };
                seed = val.parse::<u64>().map_err(|_| {
                    format!("Valor invalido '{val}' para '{tok}': debe ser un entero >= 0")
                })?;
                i += 2;
            }
            "--ciclos" | "--max-cycles" => {
                let Some(val) = tokens.get(i + 1) else {
                    return Err(format!(
                        "Falta un valor entero positivo para '{tok}' en `practica 3d`"
                    ));
                };
                let parsed = val.parse::<i64>().map_err(|_| {
                    format!("Valor invalido '{val}' para '{tok}': debe ser un entero >= 1")
                })?;
                if parsed < 1 {
                    return Err(format!(
                        "Valor invalido '{val}' para '{tok}': debe ser un entero >= 1"
                    ));
                }
                cycles = parsed as usize;
                i += 2;
            }
            other if other.starts_with('-') => {
                return Err(format!("Flag desconocido en `practica 3d`: '{other}'"));
            }
            _ => {
                goal_parts.push(tokens[i].clone());
                i += 1;
            }
        }
    }

    let goal = goal_parts.join(" ").trim().to_string();
    if goal.is_empty() {
        return Err(
            "Falta el objetivo en `practica 3d`. Ejemplo: practica 3d \"busto anime\" --ciclos 6"
                .to_string(),
        );
    }

    Ok(ParsedPractica3d {
        goal,
        cycles,
        seed,
        reference,
        profile_reference,
    })
}

struct ActiveLoopFlagGuard<'a>(&'a Arc<AtomicBool>);
impl Drop for ActiveLoopFlagGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// Only inspect the installation at this point. Window activation and input
/// belong to the motor and remain subject to its triple kill-switch.
fn prepare_motor_vision(
    cfg: &MotorPracticeConfig,
    backend: &Win32MotorBackend,
    launcher: &RealBlenderLauncher,
) -> Result<VisionGpuEngine, String> {
    crate::core::imaginator::assert_strict_lab_path(&cfg.lab_root).map_err(|e| e.to_string())?;
    match backend.locate_viewport(cfg.margins) {
        Ok(_) => {}
        Err(crate::core::motor_3d::MotorError::BlenderWindowNotFound(msg))
            if msg.to_ascii_lowercase().contains("minimizado") => {}
        Err(crate::core::motor_3d::MotorError::BlenderWindowNotFound(_)) => {
            launcher.resolve_executable().map_err(|e| e.to_string())?;
        }
        Err(other) => return Err(other.to_string()),
    }
    Ok(VisionGpuEngine::new(
        Path::new(DEFAULT_RUNTIME_DIR),
        detect_gpu_profile(),
    ))
}

fn run_explora_ui_cli_isolated(
    app_id: &str,
    goal: Option<&str>,
    max_cycles: Option<usize>,
    stop_flag: &Arc<AtomicBool>,
    in_active_loop: &Arc<AtomicBool>,
    lab_root: &Path,
) -> Result<(), String> {
    let _lab = logger::lab_scope();
    let cfg = MotorPracticeConfig {
        goal: goal.unwrap_or_default().to_string(),
        cycles: max_cycles.unwrap_or(25),
        lab_root: lab_root.to_path_buf(),
        ..MotorPracticeConfig::default()
    };
    let backend = Win32MotorBackend;
    let capturer = Win32ViewportCapturer;
    let launcher = RealBlenderLauncher::default();
    let ks = TripleKillSwitch::new(Arc::clone(stop_flag));
    in_active_loop.store(true, Ordering::SeqCst);
    let _loop_guard = ActiveLoopFlagGuard(in_active_loop);
    let mut vision = prepare_motor_vision(&cfg, &backend, &launcher)?;
    let adapter = MotorAdapter3D::with_launcher(&backend, &capturer, &ks, &launcher);
    adapter
        .explore_app_ui(app_id, cfg.cycles, goal, &cfg, Some(&mut vision))
        .map_err(|e| e.to_string())
}

/// Runs `practica 3d` strictly isolated inside `knowledge_lab/` with real Win32 mouse/keyboard + GDI eyes.
/// NEVER calls `hydrate_on_boot()`, NEVER writes `knowledge/`, NEVER pushes to Google Drive.
pub fn run_practica_3d_cli_isolated(
    tokens: &[String],
    cycles_override: Option<usize>,
    stop_flag: &Arc<AtomicBool>,
    in_active_loop: &Arc<AtomicBool>,
    lab_root: &Path,
    node_id: &str,
) -> Result<MotorPracticeReport, String> {
    let _lab = logger::lab_scope();
    let parsed = parse_practica_3d_tokens(tokens, cycles_override)?;
    let cfg = MotorPracticeConfig {
        goal: parsed.goal,
        cycles: parsed.cycles,
        seed: parsed.seed,
        reference: parsed.reference,
        profile_reference: parsed.profile_reference,
        lab_root: lab_root.to_path_buf(),
        node_id: node_id.to_string(),
        countdown_secs: 3,
        live_panel: true,
        ..MotorPracticeConfig::default()
    };

    let ks = TripleKillSwitch::new(Arc::clone(stop_flag));
    let backend = Win32MotorBackend;
    let capturer = Win32ViewportCapturer;
    let launcher = RealBlenderLauncher::default();

    in_active_loop.store(true, Ordering::SeqCst);
    let _loop_guard = ActiveLoopFlagGuard(in_active_loop);
    let mut vision = prepare_motor_vision(&cfg, &backend, &launcher)?;

    let report = run_practica_3d_with_launcher_and_io(
        &cfg,
        &backend,
        &capturer,
        &ks,
        Some(&launcher),
        Some(&mut vision),
    )?;
    print_motor_3d_summary(&report);
    Ok(report)
}

/// Testable injectable entry point for `practica 3d` through the single unified parser & boot gate.
pub fn run_practica_3d_with_io<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized>(
    cfg: &MotorPracticeConfig,
    backend: &B,
    capturer: &C,
    kill_switch: &TripleKillSwitch,
    vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<MotorPracticeReport, String> {
    run_practica_3d_with_launcher_and_io(cfg, backend, capturer, kill_switch, None, vision_gpu)
}

/// Testable entry point for `practica 3d` with optional `BlenderAppLauncher`.
pub fn run_practica_3d_with_launcher_and_io<
    B: MotorBackend + ?Sized,
    C: ViewportCapturer + ?Sized,
>(
    cfg: &MotorPracticeConfig,
    backend: &B,
    capturer: &C,
    kill_switch: &TripleKillSwitch,
    launcher: Option<&dyn BlenderAppLauncher>,
    vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<MotorPracticeReport, String> {
    let adapter = match launcher {
        Some(l) => MotorAdapter3D::with_launcher(backend, capturer, kill_switch, l),
        None => MotorAdapter3D::new(backend, capturer, kill_switch),
    };
    adapter
        .run_practice_session(cfg, vision_gpu)
        .map_err(|e| e.to_string())
}

fn print_motor_3d_summary(report: &MotorPracticeReport) {
    println!();
    println!("=============== MOTOR 3D AUTONOMO ({CORE_VERSION}) ===============");
    println!("Objetivo     : {}", report.goal);
    println!(
        "Ventana      : {} (app {}x{}, viewport {}x{} @ {},{}, auto_launch={})",
        report.window_title,
        report.full_app_rect.width(),
        report.full_app_rect.height(),
        report.safe_rect.width(),
        report.safe_rect.height(),
        report.safe_rect.left,
        report.safe_rect.top,
        report.blender_auto_launched
    );
    if let Some(ref setup) = report.workspace_setup {
        println!(
            "Auto-Setup   : verificado={} | modo={} | intentos={} | roi_delta_px={:.3}% | remesh={} | simetria_x={}",
            setup.verified,
            setup.detected_mode.as_str(),
            setup.attempts,
            setup.probe_pixel_delta * 100.0,
            setup.remesh_requested,
            setup.symmetry_x_requested
        );
        let count = |n: Option<u64>| n.map_or_else(|| "n/d".to_string(), |n| n.to_string());
        println!("Vertices HUD | {} -> {}", count(setup.vertices_before), count(setup.vertices_after));
    }
    println!(
        "Resultados   : {} ciclos | {} aceptados | {} UNDO | {} sin evidencia | mejor score {:.3}",
        report.cycles_attempted,
        report.accepted_strokes,
        report.reverted_strokes,
        report.no_evidence_strokes,
        report.best_score
    );
    let fmt_opt = |v: Option<f32>| v.map_or_else(|| "n/d".to_string(), |s| format!("{s:.4}"));
    println!(
        "Scores vista : frente={} | perfil={} | combinado={:.4}",
        fmt_opt(report.best_front_score),
        fmt_opt(report.best_profile_score),
        report.combined_score
    );
    if let Some(ref reason) = report.aborted_reason {
        println!("Kill-switch  : DETENIDO ({reason})");
    }
    println!(
        "Shard lab    : {} (aislado de knowledge/)",
        report.shard_path.display()
    );
    println!("==================================================================");
    println!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mind::ConceptNode;
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn strips_inline_study_and_cycle_flags() {
        let parsed =
            parse_effective_command("aprende hardware de pc --solo-estudio --ciclos 4").unwrap();
        assert_eq!(parsed.cleaned_cmd(), "aprende hardware de pc");
        assert!(parsed.study_only);
        assert_eq!(parsed.max_cycles, Some(4));
        assert!(parsed.requires_production_hydration());
    }

    #[test]
    fn adversarial_v394_test_2_reference_png_via_unified_parser(
    ) -> Result<(), Box<dyn std::error::Error>> {
        use crate::core::motor_3d::{score_against_target, Silhouette, ViewportAngle};
        use image::{Rgb, RgbImage, Rgba, RgbaImage};

        let id = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = env::temp_dir().join(format!("doto 394 frente {id}.png"));
        // The RGB channels are identical. Only alpha identifies this displaced subject.
        let png = RgbaImage::from_fn(160, 128, |x, y| {
            let half_width = 34 - y.saturating_sub(72) / 2;
            let inside = (14..117).contains(&y) && x.abs_diff(104) <= half_width;
            Rgba([100, 100, 100, if inside { 255 } else { 0 }])
        });
        png.save(&path)?;
        let profile = PathBuf::from(r"C:\Mis modelos\O'Connor\Perfil.JPG");
        let line = format!(
            r#"practica 3d "cabeza anime" --referencia "{}" --referencia-perfil "{}" --ciclos 3 --semilla 7"#,
            path.display(),
            profile.display()
        );
        let direct = [
            "practica",
            "3d",
            "cabeza anime",
            "--referencia",
            path.to_str().ok_or("non-UTF8 test path")?,
            "--referencia-perfil",
            profile.to_str().ok_or("non-UTF8 profile")?,
            "--ciclos",
            "3",
            "--semilla",
            "7",
        ]
        .map(str::to_owned);
        let parsed = parse_effective_command(&line)?;
        assert_eq!(parsed, parse_effective_command_tokens(&direct)?);
        assert_eq!(
            parsed,
            parse_effective_command_tokens(&["--once".to_owned(), line])?
        );
        assert!(!parsed.requires_production_hydration());
        let CommandKind::Practica3d { tokens } = parsed.kind else {
            return Err("expected isolated practice".into());
        };
        let practice = parse_practica_3d_tokens(&tokens, parsed.max_cycles)?;
        assert_eq!(practice.goal, "cabeza anime");
        assert_eq!((practice.cycles, practice.seed), (3, 7));
        assert_eq!(practice.profile_reference.as_ref(), Some(&profile));
        let reference = practice.reference.as_deref().ok_or("missing front path")?;
        assert_eq!(reference, path);
        let loaded = Silhouette::from_reference(reference);
        fs::remove_file(&path)?;
        let target = loaded?;
        let circle = RgbImage::from_fn(128, 128, |x, y| {
            let d2 = x.abs_diff(64).pow(2) + y.abs_diff(64).pow(2);
            Rgb([if d2 <= 44 * 44 { 200 } else { 35 }; 3])
        });
        let sphere = Silhouette::from_viewport(&circle).ok_or("missing sphere")?;
        let front = ViewportAngle::Front;
        assert_eq!(score_against_target(&target, &target, front).iou, 1.0);
        assert!(score_against_target(&sphere, &target, front).iou < 1.0);
        Ok(())
    }

    #[test]
    fn v394_rejects_missing_or_duplicate_references_before_boot() {
        for options in [
            "--referencia",
            "--referencia-perfil ''",
            "--referencia --ciclos 2",
            "--referencia --verbose frente.png",
            "--referencia archivo.txt",
            "--referencia uno.png --referencia dos.jpg",
            "--referencia-perfil uno.PNG --referencia-perfil dos.jpeg",
        ] {
            let line = format!("practica 3d rostro {options}");
            assert!(parse_effective_command(&line).is_err(), "{line}");
        }
    }

    #[test]
    fn explora_ui_uses_the_same_isolated_route_for_argv_once_and_console() {
        let expected = CommandKind::ExploraUi {
            app_id: "blender".into(),
            goal: Some("sculpt_mode".into()),
        };
        for parsed in [
            parse_effective_command(r#"explora ui "blender" --ciclos 25 --objetivo "sculpt_mode""#),
            parse_effective_command(
                r#"-c 'explora UI Blender --objetivo "Sculpt Mode"' --ciclos 25"#,
            ),
            parse_effective_command_tokens(&[
                "--verbose".into(),
                "explora".into(),
                "ui".into(),
                "blender".into(),
                "--objetivo".into(),
                "sculpt-mode".into(),
                "--max-cycles".into(),
                "25".into(),
            ]),
        ] {
            let command = parsed.expect("valid UI command");
            assert_eq!(command.kind, expected);
            assert_eq!(command.max_cycles, Some(25));
            assert!(command.is_explora_ui());
            assert!(command.is_isolated_lab_command());
            assert!(!command.requires_production_hydration());
        }
        let no_goal = parse_effective_command("explora ui blender").expect("optional UI goal");
        assert!(matches!(
            no_goal.kind,
            CommandKind::ExploraUi { goal: None, .. }
        ));
        assert_eq!(no_goal.max_cycles, None);
    }

    #[test]
    fn explora_ui_rejects_unsafe_or_incomplete_commands_before_hydration() {
        for line in [
            "explora",
            "explora ui",
            "explora ui ../knowledge",
            "explora ui krita",
            "explora ui blender --ciclos 0",
            "explora ui blender --ciclos -1",
            "explora ui blender --ciclos 8 --max-cycles 9",
            "explora ui blender --objetivo",
            "explora ui blender --objetivo quit",
            "explora ui blender --objetivo edit_mode --objetivo sculpt_mode",
            "explora ui blender sync",
            "explora ui blender --setup",
            "--smoke-v35 --once 'explora ui blender'",
        ] {
            assert!(parse_effective_command(line).is_err(), "{line}");
        }
        let args = ["explora".into(), "ui".into(), "blender".into()];
        let prod = Path::new("knowledge");
        let err = evaluate_boot_and_run_lab_if_applicable(&args, prod, prod, "test")
            .expect_err("reject a production path before starting Win32 I/O");
        assert!(err.contains("LabIsolationViolation"), "{err}");
    }

    #[test]
    fn startup_modes_cannot_override_imagina_in_either_order() {
        for mode in [
            "--setup",
            "--smoke-v35",
            "--smoke-v31",
            "--smoke-v32",
            "--smoke-v321",
            "--smoke-bridge",
            "--smoke-f3",
        ] {
            for input in [
                format!("{mode} imagina 3d busto"),
                format!("imagina 3d busto {mode}"),
                format!(r#"--once "{mode} imagina 3d busto""#),
                format!(r#"-c "imagina 3d busto" {mode}"#),
                format!(r#"{mode} --once "--solo-estudio imagina 3d busto""#),
            ] {
                let err = parse_effective_command(&input).unwrap_err();
                assert_eq!(err.flag_or_token, mode);
                assert!(err.message.contains("imagina"));
            }
            let standalone = parse_effective_command(&format!("--verbose {mode}")).unwrap();
            assert_eq!(standalone.kind, CommandKind::Empty);
        }
        assert!(parse_effective_command("--smoke-v35").unwrap().smoke_v35);
        assert!(parse_effective_command("--setup").unwrap().setup_only);
    }

    #[test]
    fn apostrophes_preserve_study_mode_and_cycle_limit() {
        for input in [
            "aprende blender al estilo de O'Connor --solo-estudio --ciclos 1",
            r#"--once "aprende blender al estilo de O'Connor --solo-estudio --ciclos 1""#,
            r#"aprende blender "al estilo de O'Connor" --solo-estudio --ciclos 1"#,
            "aprende blender 'al estilo de O'Connor' --solo-estudio --ciclos 1",
        ] {
            let parsed = parse_effective_command(input).unwrap();
            assert_eq!(
                parsed.cleaned_cmd(),
                "aprende blender al estilo de O'Connor"
            );
            assert!(parsed.study_only);
            assert_eq!(parsed.max_cycles, Some(1));
        }
        assert!(parse_effective_command("aprende 'blender --solo-estudio").is_err());
        assert!(parse_effective_command(r#"--once "imagina 3d busto"#).is_err());
        assert!(parse_effective_command_tokens(&["--once".into(), String::new()]).is_err());
    }

    #[test]
    fn imagina_numeric_options_require_values_for_all_aliases() {
        for flag in [
            "--semilla",
            "--seed",
            "-s",
            "--generaciones",
            "--generations",
            "-g",
        ] {
            let input = format!("imagina 3d busto {flag}");
            let err = parse_imagina_command(&input).unwrap_err();
            assert!(err.contains(flag) && err.contains("Falta"), "{err}");
            let err = parse_imagina_command(&format!("{input} --sin-macros")).unwrap_err();
            assert!(err.contains(flag), "{err}");
        }
        let valid = parse_imagina_command("imagina 3d busto -g 30 -s 0").unwrap();
        assert_eq!(valid.generations, 30);
        assert_eq!(valid.seed, 0);
    }

    #[test]
    fn parses_imagina_cli_command_with_quotes_and_flags() {
        let parsed = parse_imagina_command(
            "imagina 3d \"busto organico simetrico\" --generaciones 15 --semilla 999 --con-macros",
        )
        .unwrap();
        assert_eq!(parsed.domain, "3d");
        assert_eq!(parsed.goal, "busto organico simetrico");
        assert_eq!(parsed.generations, 15);
        assert_eq!(parsed.seed, 999);
        assert!(parsed.use_saved_macros);

        let parsed_logic =
            parse_imagina_command("imagina logic \"formula de gravedad\" --semilla 7 --sin-macros")
                .unwrap();
        assert_eq!(parsed_logic.domain, "logic");
        assert_eq!(parsed_logic.goal, "formula de gravedad");
        assert_eq!(parsed_logic.generations, 12);
        assert_eq!(parsed_logic.seed, 7);
        assert!(!parsed_logic.use_saved_macros);

        // Verify direct positional CLI subcommand AND `--once` detection via SINGLE unified parser
        let direct = parse_effective_command_tokens(&[
            "imagina".into(),
            "logic".into(),
            "interpolacion lineal".into(),
            "--generaciones".into(),
            "6".into(),
            "--semilla".into(),
            "42".into(),
        ])
        .unwrap();
        assert!(direct.is_imagina());
        assert!(!direct.requires_production_hydration());
        assert_eq!(direct.effective_tokens[0], "imagina");
        assert_eq!(direct.effective_tokens[2], "interpolacion lineal");

        let once = parse_effective_command_tokens(&[
            "--once".into(),
            "imagina 3d \"busto\" --semilla 11".into(),
        ])
        .unwrap();
        assert!(once.is_imagina());
        assert!(!once.requires_production_hydration());
        assert_eq!(once.effective_tokens[0], "imagina");
        assert_eq!(once.effective_tokens[1], "3d");
        assert_eq!(once.effective_tokens[2], "busto");
    }

    #[test]
    fn regression_v361_cli_imagina_isolated_read_only_never_touches_production_knowledge() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_cli_iso_v361_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let prod_shards = prod_dir.join("shards");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&prod_shards).unwrap();

        // Populate a realistic production `knowledge/causal_graph.jsonl`
        let prod_graph_path = prod_dir.join("causal_graph.jsonl");
        let mut seed_graph = CausalGraph::new();
        seed_graph.mark_hydrated();
        seed_graph.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "interpolacion",
            "contexto_prod",
            vec!["lerp".into()],
            "salida exacta",
            "prod://verified",
            "pc_prod",
        ));
        seed_graph
            .save_jsonl_atomic(&prod_graph_path, None)
            .unwrap();

        // Snapshot exact SHA-256 hash, mtime, and directory entries BEFORE running `imagina`
        let bytes_before = fs::read(&prod_graph_path).unwrap();
        let hash_before = format!("{:x}", Sha256::digest(&bytes_before));
        let mtime_before = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        let mut entries_before: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries_before.sort();

        // Confirm Read-Only loader enforces `read_only=true`, `hydrated=false`, and blocks writes
        let ro_check = CausalGraph::load_read_only(&prod_graph_path, Some(&prod_shards));
        assert!(ro_check.is_read_only());
        assert!(!ro_check.is_hydrated());
        assert_eq!(ro_check.len(), 1);
        assert!(ro_check.save_jsonl_atomic(&prod_graph_path, None).is_err());
        assert!(ro_check
            .save_jsonl_atomic_checked(&prod_graph_path, None, true)
            .is_err());

        // Execute isolated CLI `imagina` flow directly against populated `knowledge/`
        let tokens = vec![
            "imagina".into(),
            "logic".into(),
            "interpolacion lineal".into(),
            "--generaciones".into(),
            "4".into(),
            "--semilla".into(),
            "42".into(),
            "--sin-macros".into(),
        ];
        let res = run_imagina_cli_isolated(&tokens, &prod_dir, &lab_root, "pc_prod").unwrap();
        assert!(res.raw_score > 0.5);
        let artifact = res
            .exported_artifact
            .expect("Debe exportar artefacto en lab");
        assert!(artifact.starts_with(&lab_root));
        assert!(res.lab_shard_path.unwrap().starts_with(&lab_root));

        // Verify `knowledge/` had ZERO writes, ZERO new files, identical SHA-256 and mtime
        let bytes_after = fs::read(&prod_graph_path).unwrap();
        let hash_after = format!("{:x}", Sha256::digest(&bytes_after));
        let mtime_after = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        let mut entries_after: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries_after.sort();

        assert_eq!(hash_before, hash_after);
        assert_eq!(bytes_before, bytes_after);
        assert_eq!(mtime_before, mtime_after);
        assert_eq!(entries_before, entries_after);

        // Also verify when `knowledge/` does NOT exist: `imagina` works in RAM and NEVER creates `knowledge/`
        let missing_prod = workspace.join("knowledge_absent");
        let lab_root2 = workspace.join("knowledge_lab_2");
        assert!(!missing_prod.exists());
        let res2 = run_imagina_cli_isolated(&tokens, &missing_prod, &lab_root2, "pc_prod").unwrap();
        assert!(res2.raw_score > 0.5);
        assert!(
            !missing_prod.exists(),
            "imagina no debe crear la carpeta 'knowledge/' si no existia"
        );
        assert!(lab_root2.is_dir());

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v362_compound_flags_once_solo_estudio_imagina_stays_read_only() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_compound_v362_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let prod_shards = prod_dir.join("shards");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&prod_shards).unwrap();

        let prod_graph_path = prod_dir.join("causal_graph.jsonl");
        let mut seed_graph = CausalGraph::new();
        seed_graph.mark_hydrated();
        seed_graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "busto",
            "mesh_base",
            vec!["simetria".into()],
            "forma limpia",
            "prod://verified",
            "pc_prod",
        ));
        seed_graph
            .save_jsonl_atomic(&prod_graph_path, None)
            .unwrap();

        let bytes_before = fs::read(&prod_graph_path).unwrap();
        let hash_before = format!("{:x}", Sha256::digest(&bytes_before));
        let mtime_before = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();

        // Compound invocation: `--once "--solo-estudio imagina 3d busto --generaciones 3 --semilla 42"`
        let parsed_cli = parse_effective_command_tokens(&[
            "--once".into(),
            "--solo-estudio imagina 3d busto --generaciones 3 --semilla 42".into(),
        ])
        .expect("Debe parsear limpiamente sin activar hydrate_on_boot");
        assert!(parsed_cli.is_imagina());
        assert!(parsed_cli.study_only);
        assert!(!parsed_cli.requires_production_hydration());
        let direct_tokens = parsed_cli.effective_tokens.clone();
        assert_eq!(direct_tokens[0], "imagina");
        assert_eq!(direct_tokens[1], "3d");
        assert_eq!(direct_tokens[2], "busto");

        // Also verify REPL / nested compound flags through the exact same parser
        let nested = parse_effective_command(
            "--verbose --ciclos 5 --solo-estudio imagina 3d \"busto organico\" --semilla 7",
        )
        .unwrap();
        assert!(nested.is_imagina());
        assert!(nested.study_only);
        assert_eq!(nested.max_cycles, Some(5));
        assert!(nested.verbose);
        assert!(!nested.requires_production_hydration());
        assert_eq!(nested.effective_tokens[0], "imagina");
        assert_eq!(nested.effective_tokens[2], "busto organico");

        // Execute isolated read-only lab path and prove `knowledge/` suffered ZERO modifications
        let res =
            run_imagina_cli_isolated(&direct_tokens, &prod_dir, &lab_root, "pc_prod").unwrap();
        assert!(res.raw_score > 0.0);
        assert!(res.exported_artifact.unwrap().starts_with(&lab_root));

        let bytes_after = fs::read(&prod_graph_path).unwrap();
        let hash_after = format!("{:x}", Sha256::digest(&bytes_after));
        let mtime_after = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        assert_eq!(hash_before, hash_after);
        assert_eq!(bytes_before, bytes_after);
        assert_eq!(mtime_before, mtime_after);

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v363_unified_parser_rejects_negative_ciclos_before_hydration_and_touches_nothing()
    {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_unified_v363_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let prod_shards = prod_dir.join("shards");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&prod_shards).unwrap();

        let prod_graph_path = prod_dir.join("causal_graph.jsonl");
        let mut seed_graph = CausalGraph::new();
        seed_graph.mark_hydrated();
        seed_graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "busto",
            "mesh_base",
            vec!["simetria".into()],
            "silueta valida",
            "prod://verified",
            "pc_prod",
        ));
        seed_graph
            .save_jsonl_atomic(&prod_graph_path, None)
            .unwrap();

        let bytes_before = fs::read(&prod_graph_path).unwrap();
        let hash_before = format!("{:x}", Sha256::digest(&bytes_before));
        let mtime_before = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();

        // Exact QA audit reproduction: `doto --once "--ciclos -1 imagina 3d busto"`
        let bad_argv = vec!["--once".into(), "--ciclos -1 imagina 3d busto".into()];
        let parse_err = parse_effective_command_tokens(&bad_argv)
            .expect_err("El parser unificado debe rechazar '--ciclos -1' con CliParseError ANTES de hydrate_on_boot");
        assert!(parse_err.to_string().contains("-1"));

        // Boot gate MUST abort immediately without hydrating or touching `knowledge/`
        let boot_err =
            evaluate_boot_and_run_lab_if_applicable(&bad_argv, &prod_dir, &lab_root, "pc_prod")
                .expect_err("El boot gate debe fallar antes de hydrate_on_boot con '--ciclos -1'");
        assert!(boot_err.contains("CliParseError"));

        // Verify `knowledge/` had ZERO writes, ZERO modifications, and `knowledge_lab/` wasn't even created
        let bytes_after = fs::read(&prod_graph_path).unwrap();
        let hash_after = format!("{:x}", Sha256::digest(&bytes_after));
        let mtime_after = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        assert_eq!(hash_before, hash_after);
        assert_eq!(bytes_before, bytes_after);
        assert_eq!(mtime_before, mtime_after);
        assert!(!lab_root.exists());

        // Also verify absent `knowledge/` directory is NEVER created on parse error
        let absent_prod = workspace.join("knowledge_absent");
        assert!(evaluate_boot_and_run_lab_if_applicable(
            &bad_argv,
            &absent_prod,
            &lab_root,
            "pc_prod"
        )
        .is_err());
        assert!(!absent_prod.exists());

        // And with valid `--ciclos 3`, the EXACT SAME parser resolves directly to `LabReadOnlyExecuted`
        let valid_argv = vec![
            "--once".into(),
            "--ciclos 3 --solo-estudio imagina 3d busto --generaciones 3 --semilla 42".into(),
        ];
        let decision =
            evaluate_boot_and_run_lab_if_applicable(&valid_argv, &prod_dir, &lab_root, "pc_prod")
                .unwrap();
        assert_eq!(decision, BootDecision::LabReadOnlyExecuted);
        assert_eq!(fs::read(&prod_graph_path).unwrap(), bytes_before);

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v362_failed_drive_login_as_first_command_preserves_local_nodes_in_estado() {
        use crate::core::cloud_drive::DriveConfig;

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_login_fail_v362_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let shards_dir = prod_dir.join("shards");
        fs::create_dir_all(&shards_dir).unwrap();

        let primary_path = prod_dir.join("causal_graph.jsonl");
        let shard_path = shards_dir.join("pc_local.jsonl");

        // Seed 2 nodes in `knowledge/causal_graph.jsonl` + 1 extra node in `knowledge/shards/pc_local.jsonl` (3 total)
        let mut disk_primary = CausalGraph::new();
        disk_primary.mark_hydrated();
        disk_primary.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "ownership",
            "borrow_checker",
            vec!["cargo test".into()],
            "compila sin data races",
            "local://1",
            "pc_local",
        ));
        disk_primary.upsert_concept(ConceptNode::new_hypothesis(
            "hardware",
            "gpu",
            "directml",
            vec!["perfilar vram".into()],
            "<1800 MB",
            "local://2",
            "pc_local",
        ));
        disk_primary.save_jsonl_atomic(&primary_path, None).unwrap();

        let mut disk_shard = CausalGraph::new();
        disk_shard.mark_hydrated();
        disk_shard.upsert_concept(ConceptNode::new_hypothesis(
            "anatomia",
            "proporciones",
            "base_mesh",
            vec!["medir cabezas".into()],
            "7 cabezas",
            "local://3",
            "pc_local",
        ));
        disk_shard.save_jsonl_atomic(&shard_path, None).unwrap();

        let drive = DriveSyncClient::new(DriveConfig {
            client_id: "cid_test".into(),
            client_secret: "csec_test".into(),
            folder_id: "folder_test".into(),
            node_id: "pc_local".into(),
            token_path: workspace.join("runtime").join("missing_token.json"),
            local_shards_dir: shards_dir.clone(),
        })
        .unwrap();

        // Start session cleanly in read-only mode (simulating interactive boot before any command)
        let mut session_graph = CausalGraph::load_read_only(&primary_path, Some(&shards_dir));
        let mut production_hydrated = false;
        assert_eq!(session_graph.len(), 3);

        // First command: `drive login` FAILS (e.g. OAuth canceled / network error)
        let login_err = handle_session_drive_login_outcome(
            &drive,
            &mut session_graph,
            &primary_path,
            Err("OAuth cancelado o sin conexion".to_string()),
            &mut production_hydrated,
        )
        .expect_err("drive login fallido debe devolver Err");
        assert!(login_err.contains("OAuth"));
        assert!(!production_hydrated);

        // Second command: `estado` MUST report ALL 3 local nodes (NEVER 0) while keeping writes locked!
        session_graph.ensure_local_read_only_loaded(&primary_path, Some(&shards_dir));
        assert_eq!(
            session_graph.len(),
            3,
            "estado tras drive login fallido debe mostrar los 3 nodos locales reales, nunca 0"
        );
        assert!(session_graph.is_local_loaded());
        assert!(!session_graph.is_hydrated());
        assert!(!session_graph.is_write_enabled());
        assert!(
            session_graph
                .save_jsonl_atomic(&primary_path, None)
                .is_err(),
            "El guardado destructivo debe seguir estrictamente bloqueado tras drive login fallido"
        );

        let dummy_store = KnowledgeStore::load_or_create(
            prod_dir.join("doto_knowledge.json"),
            prod_dir.join("seen_sources.json"),
        )
        .unwrap();
        let estado_txt = format_causal_status(&session_graph, &drive, &dummy_store);
        assert!(estado_txt.contains("Conceptos     : 3 nodos causales verificables (JSONL)"));
        assert!(estado_txt.contains("local_loaded=true | write_enabled=false"));

        // Also test case where graph started completely empty and `reconnect_after_login` fails (missing token)
        let mut empty_graph = CausalGraph::new();
        let mut hydrated_flag = false;
        let reconn = handle_session_drive_login_outcome(
            &drive,
            &mut empty_graph,
            &primary_path,
            Ok(()),
            &mut hydrated_flag,
        )
        .unwrap();
        assert_eq!(reconn.mode, SyncMode::BootSyncIncomplete);
        assert!(!hydrated_flag);
        assert_eq!(empty_graph.len(), 3);
        assert!(empty_graph.is_local_loaded());
        assert!(!empty_graph.is_write_enabled());

        let _ = fs::remove_dir_all(&workspace);
    }

    /// Adversarial Test 1 (Aislamiento `lab` via parser único):
    /// Executing `practica 3d "busto anime" --ciclos 3` via the single unified parser MUST NEVER
    /// trigger `hydrate_on_boot()` or write/modify anything in production `knowledge/`.
    #[test]
    fn adversarial_test_1_practica_3d_unified_parser_stays_isolated_and_never_touches_knowledge() {
        use crate::core::motor_3d::{
            load_verified_motor_records, CageMargins, CageZone, MotorBackend, MotorButton,
            MotorError, MotorKey, ScreenRect, ViewportCage, ViewportCapturer,
        };
        use image::{Rgb, RgbImage};
        use std::sync::Mutex;

        struct IsolatedMockBackend {
            cage: ViewportCage,
            cursor: Mutex<(i32, i32)>,
        }
        impl MotorBackend for IsolatedMockBackend {
            fn locate_viewport(&self, _margins: CageMargins) -> Result<ViewportCage, MotorError> {
                Ok(self.cage.clone())
            }
            fn focus_viewport(&self, _cage: &ViewportCage) -> Result<(), MotorError> {
                Ok(())
            }
            fn is_viewport_foreground(&self, _cage: &ViewportCage) -> bool {
                true
            }
            fn cursor_pos(&self) -> Option<(i32, i32)> {
                Some(*self.cursor.lock().unwrap())
            }
            fn move_cursor_in_zone(
                &self,
                cage: &ViewportCage,
                zone: CageZone,
                x: i32,
                y: i32,
            ) -> Result<(i32, i32), MotorError> {
                let c = cage.clamp_in_zone(zone, x, y);
                *self.cursor.lock().unwrap() = c;
                Ok(c)
            }
            fn mouse_down(&self, _button: MotorButton) -> Result<(), MotorError> {
                Ok(())
            }
            fn mouse_up(&self, _button: MotorButton) -> Result<(), MotorError> {
                Ok(())
            }
            fn key_down(&self, _key: MotorKey) -> Result<(), MotorError> {
                Ok(())
            }
            fn key_up(&self, _key: MotorKey) -> Result<(), MotorError> {
                Ok(())
            }
            fn type_unicode_char(&self, _ch: char) -> Result<(), MotorError> {
                Ok(())
            }
            fn sleep_ms(&self, _ms: u64) {}
        }

        struct ImprovingCapturer {
            frames: Vec<RgbImage>,
            idx: Mutex<usize>,
        }
        impl ViewportCapturer for ImprovingCapturer {
            fn inspect_mode_hud_override(&self) -> Option<String> {
                Some("Sculpt Mode".into())
            }

            fn capture_viewport(&self, _cage: &ViewportCage) -> Result<RgbImage, MotorError> {
                let mut i = self.idx.lock().unwrap();
                let img = self.frames[*i % self.frames.len()].clone();
                *i += 1;
                Ok(img)
            }
        }

        let make_frame = |asym: i32| {
            let mut img = RgbImage::from_pixel(160, 120, Rgb([40, 42, 48]));
            for y in 0..120u32 {
                for x in 0..160u32 {
                    let mut dx = (x as f32 - 80.0) / 27.0;
                    let dy = (y as f32 - 60.0) / 37.0;
                    if asym != 0 && x > 80 {
                        dx = (x as i32 - 80 - asym) as f32 / 39.0;
                    }
                    if dx * dx + dy * dy <= 1.0 {
                        img.put_pixel(x, y, Rgb([200, 202, 210]));
                    }
                }
            }
            img
        };

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_adv1_practica3d_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let prod_shards = prod_dir.join("shards");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&prod_shards).unwrap();

        let prod_graph_path = prod_dir.join("causal_graph.jsonl");
        let mut prod_graph = CausalGraph::new();
        prod_graph.mark_hydrated();
        prod_graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "busto",
            "prod_seed",
            vec!["sculpt".into()],
            "forma",
            "prod://src",
            "pc_prod",
        ));
        prod_graph
            .save_jsonl_atomic(&prod_graph_path, None)
            .unwrap();

        let bytes_before = fs::read(&prod_graph_path).unwrap();
        let hash_before = format!("{:x}", Sha256::digest(&bytes_before));
        let mtime_before = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        let mut entries_before: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries_before.sort();

        // 1. Parse via SINGLE unified parser (both `--once` and direct CLI forms)
        let parsed = parse_effective_command_tokens(&[
            "--once".into(),
            "practica 3d \"busto anime\" --ciclos 3 --semilla 42".into(),
        ])
        .unwrap();
        assert!(parsed.is_practica_3d());
        assert!(parsed.is_isolated_lab_command());
        assert!(
            !parsed.requires_production_hydration(),
            "practica 3d NUNCA debe disparar hydrate_on_boot()"
        );
        assert_eq!(parsed.max_cycles, Some(3));

        // Compound invalid flag `--ciclos -1` MUST fail cleanly before touching anything
        assert!(parse_effective_command("practica 3d \"busto anime\" --ciclos -1").is_err());

        // 2. Execute parsed `practica 3d` command with deterministic backend into `knowledge_lab/`
        let tokens = match &parsed.kind {
            CommandKind::Practica3d { tokens } => tokens.clone(),
            other => panic!("Se esperaba CommandKind::Practica3d, obtuvo: {other:?}"),
        };
        let p3d = parse_practica_3d_tokens(&tokens, parsed.max_cycles).unwrap();
        assert_eq!(p3d.goal, "busto anime");
        assert_eq!(p3d.cycles, 3);
        assert_eq!(p3d.seed, 42);

        let cage = ViewportCage::from_client_rect(
            999,
            "Blender 5.3",
            ScreenRect {
                left: 0,
                top: 0,
                right: 1600,
                bottom: 900,
            },
            CageMargins::default(),
        )
        .unwrap();
        let center = cage.norm_to_screen(0.5, 0.5);
        let backend = IsolatedMockBackend {
            cage,
            cursor: Mutex::new(center),
        };
        let bad = make_frame(16);
        let good = make_frame(0);
        let capturer = ImprovingCapturer {
            frames: vec![
                bad.clone(),
                good.clone(),
                bad.clone(),
                good.clone(),
                bad,
                good,
            ],
            idx: Mutex::new(0),
        };
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let cfg = MotorPracticeConfig {
            goal: p3d.goal,
            cycles: p3d.cycles,
            seed: p3d.seed,
            lab_root: lab_root.clone(),
            node_id: "pc_adv1".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: false,
            ..MotorPracticeConfig::default()
        };

        let report = run_practica_3d_with_io(&cfg, &backend, &capturer, &ks, None).unwrap();
        assert_eq!(report.accepted_strokes, 3);
        assert!(report.shard_path.starts_with(&lab_root));
        assert_eq!(
            load_verified_motor_records(&report.shard_path)
                .unwrap()
                .len(),
            3
        );

        // 3. Prove production `knowledge/` suffered ZERO writes, identical SHA-256, identical mtime, identical entries!
        let bytes_after = fs::read(&prod_graph_path).unwrap();
        let hash_after = format!("{:x}", Sha256::digest(&bytes_after));
        let mtime_after = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        let mut entries_after: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries_after.sort();

        assert_eq!(hash_before, hash_after);
        assert_eq!(bytes_before, bytes_after);
        assert_eq!(mtime_before, mtime_after);
        assert_eq!(entries_before, entries_after);

        // 4. Prove lab guard rejects pointing `lab_root` at production `knowledge/`!
        let hostile_cfg = MotorPracticeConfig {
            lab_root: prod_dir.clone(),
            ..cfg
        };
        let err =
            run_practica_3d_with_io(&hostile_cfg, &backend, &capturer, &ks, None).unwrap_err();
        assert!(err.contains("LabIsolationViolation"), "err={err}");

        let _ = fs::remove_dir_all(&workspace);
    }

    /// Core.3.8.0-lab Adversarial Test 4 (Aislamiento `lab` completo con auto-launch y auto-setup):
    /// Executing `practica 3d` with autonomous launcher + `setup_sculpt_workspace` + sculpting cycles
    /// MUST NEVER trigger `hydrate_on_boot()` or modify production `knowledge/`.
    #[test]
    fn adversarial_v380_test_4_practica_3d_with_auto_setup_never_touches_knowledge_or_hydrates() {
        use crate::core::motor_3d::{
            load_verified_motor_records, BlenderAppLauncher, CageMargins, CageZone, MotorBackend,
            MotorButton, MotorError, MotorKey, ScreenRect, ViewportCapturer, WindowCage,
        };
        use image::{Rgb, RgbImage};
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;

        struct AutoLaunchMockBackend {
            cage: WindowCage,
            opened: Arc<AtomicBool>,
            cursor: Mutex<(i32, i32)>,
        }
        impl MotorBackend for AutoLaunchMockBackend {
            fn locate_viewport(&self, _margins: CageMargins) -> Result<WindowCage, MotorError> {
                if self.opened.load(Ordering::SeqCst) {
                    Ok(self.cage.clone())
                } else {
                    Err(MotorError::BlenderWindowNotFound("cerrado".into()))
                }
            }
            fn focus_viewport(&self, _cage: &WindowCage) -> Result<(), MotorError> {
                Ok(())
            }
            fn is_viewport_foreground(&self, _cage: &WindowCage) -> bool {
                true
            }
            fn cursor_pos(&self) -> Option<(i32, i32)> {
                Some(*self.cursor.lock().unwrap())
            }
            fn move_cursor_in_zone(
                &self,
                cage: &WindowCage,
                zone: CageZone,
                x: i32,
                y: i32,
            ) -> Result<(i32, i32), MotorError> {
                let pt = cage.clamp_in_zone(zone, x, y);
                *self.cursor.lock().unwrap() = pt;
                Ok(pt)
            }
            fn mouse_down(&self, _button: MotorButton) -> Result<(), MotorError> {
                Ok(())
            }
            fn mouse_up(&self, _button: MotorButton) -> Result<(), MotorError> {
                Ok(())
            }
            fn key_down(&self, _key: MotorKey) -> Result<(), MotorError> {
                Ok(())
            }
            fn key_up(&self, _key: MotorKey) -> Result<(), MotorError> {
                Ok(())
            }
            fn type_unicode_char(&self, _ch: char) -> Result<(), MotorError> {
                Ok(())
            }
            fn sleep_ms(&self, _ms: u64) {}
        }

        struct FakeLauncher {
            opened: Arc<AtomicBool>,
        }
        impl BlenderAppLauncher for FakeLauncher {
            fn resolve_executable(&self) -> Result<PathBuf, MotorError> {
                Ok(PathBuf::from(r"C:\Fake\Blender 5.3\blender.exe"))
            }
            fn spawn_detached(&self, _exe: &Path) -> Result<(), MotorError> {
                self.opened.store(true, Ordering::SeqCst);
                Ok(())
            }
        }

        struct SeqCap {
            frames: Vec<RgbImage>,
            idx: Mutex<usize>,
        }
        impl ViewportCapturer for SeqCap {
            fn inspect_mode_hud_override(&self) -> Option<String> {
                Some("Sculpt Mode".into())
            }

            fn capture_viewport(&self, _cage: &WindowCage) -> Result<RgbImage, MotorError> {
                let mut i = self.idx.lock().unwrap();
                let img = self.frames[*i % self.frames.len()].clone();
                *i += 1;
                Ok(img)
            }
        }

        let make_frame = |asym: i32| {
            let mut img = RgbImage::from_pixel(160, 120, Rgb([40, 42, 48]));
            for y in 0..120u32 {
                for x in 0..160u32 {
                    let mut dx = (x as f32 - 80.0) / 27.0;
                    let dy = (y as f32 - 60.0) / 37.0;
                    if asym != 0 && x > 80 {
                        dx = (x as i32 - 80 - asym) as f32 / 39.0;
                    }
                    if dx * dx + dy * dy <= 1.0 {
                        img.put_pixel(x, y, Rgb([200, 202, 210]));
                    }
                }
            }
            img
        };

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let workspace = std::env::temp_dir().join(format!("doto_v380_adv4_iso_{nanos}"));
        let prod_dir = workspace.join("knowledge");
        let prod_shards = prod_dir.join("shards");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&prod_shards).unwrap();

        let prod_graph_path = prod_dir.join("causal_graph.jsonl");
        let mut prod_graph = CausalGraph::new();
        prod_graph.mark_hydrated();
        prod_graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "esculpido",
            "seed_prod",
            vec!["sculpt".into()],
            "malla",
            "prod://ref",
            "pc_prod",
        ));
        prod_graph
            .save_jsonl_atomic(&prod_graph_path, None)
            .unwrap();

        let bytes_before = fs::read(&prod_graph_path).unwrap();
        let hash_before = format!("{:x}", Sha256::digest(&bytes_before));
        let mtime_before = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();

        // Single unified parser gate: compound `--once` with `--solo-estudio` + `practica 3d` MUST NOT hydrate prod!
        let parsed = parse_effective_command_tokens(&[
            "--once".into(),
            "--solo-estudio practica 3d \"cabeza anime\" --ciclos 2 --semilla 77".into(),
        ])
        .unwrap();
        assert!(parsed.is_practica_3d());
        assert!(!parsed.requires_production_hydration());

        let tokens = match &parsed.kind {
            CommandKind::Practica3d { tokens } => tokens.clone(),
            other => panic!("Esperado Practica3d, obtuvo {other:?}"),
        };
        let p3d = parse_practica_3d_tokens(&tokens, parsed.max_cycles).unwrap();

        let cage = WindowCage::from_client_rect(
            42,
            "Blender 5.3",
            ScreenRect {
                left: 0,
                top: 0,
                right: 1600,
                bottom: 900,
            },
            CageMargins::default(),
        )
        .unwrap();
        let opened = Arc::new(AtomicBool::new(false));
        let backend = AutoLaunchMockBackend {
            cursor: Mutex::new(cage.norm_to_screen(0.5, 0.5)),
            cage,
            opened: Arc::clone(&opened),
        };
        let launcher = FakeLauncher { opened };
        let bad = make_frame(16);
        let good = make_frame(0);
        // Frames: [setup probe before, setup probe after, cycle1 before, cycle1 after, cycle2 before, cycle2 after]
        let capturer = SeqCap {
            frames: vec![
                bad.clone(),
                good.clone(),
                bad.clone(),
                good.clone(),
                bad,
                good,
            ],
            idx: Mutex::new(0),
        };
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let cfg = MotorPracticeConfig {
            goal: p3d.goal,
            cycles: p3d.cycles,
            seed: p3d.seed,
            lab_root: lab_root.clone(),
            node_id: "pc_v380_iso".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_launch_blender: true,
            auto_setup_workspace: true,
            ..MotorPracticeConfig::default()
        };

        let report = run_practica_3d_with_launcher_and_io(
            &cfg,
            &backend,
            &capturer,
            &ks,
            Some(&launcher),
            None,
        )
        .unwrap();
        assert!(report.blender_auto_launched);
        assert!(report.workspace_setup.as_ref().is_some_and(|s| s.verified));
        assert_eq!(report.accepted_strokes, 2);
        assert!(report.shard_path.starts_with(&lab_root));
        assert_eq!(
            load_verified_motor_records(&report.shard_path)
                .unwrap()
                .len(),
            2
        );

        // Production `knowledge/` MUST remain 100% untouched (identical bytes, hash, and mtime)!
        let bytes_after = fs::read(&prod_graph_path).unwrap();
        let hash_after = format!("{:x}", Sha256::digest(&bytes_after));
        let mtime_after = fs::metadata(&prod_graph_path).unwrap().modified().unwrap();
        assert_eq!(bytes_before, bytes_after);
        assert_eq!(hash_before, hash_after);
        assert_eq!(mtime_before, mtime_after);

        let _ = fs::remove_dir_all(&workspace);
    }
}

//! **Doto Core.3.9.6-lab — Universal Imaginator (`src/core/imaginator/`)**
//!
//! 100% pure-Rust, 0% LLM, 0% Python creative synthesis & recombination engine:
//! - Directed Acyclic Graph genomes (`ConceptGenome`) with deterministic `ChaCha8Rng` mutation/crossover
//! - Hierarchical `MacroNode` compression persisted strictly in `knowledge_lab/macros.jsonl`
//! - Domain-agnostic `DomainAdapter` trait
//! - Hybrid MCTS (UCB1) + Parallel Evolution (`rayon`) search engine (`ImaginatorEngine`)
//! - Strict `knowledge_lab/` isolation guard: canonical + symlink + NTFS junction verification
//!   across final targets AND `.tmp`/`.bak`/`.bak.tmp` temp files — NEVER writes to `knowledge/`.

pub mod adapter;
pub mod adapters;
pub mod genome;
pub mod search;

pub use adapter::{DecodeError, DomainAdapter, EvaluationReport, RuleViolation};
pub use adapters::ast_logic::AstLogicAdapter;
pub use adapters::sdf_3d::Sdf3dAdapter;
pub use genome::{
    extract_recurring_macros, load_macros_jsonl, save_macros_jsonl_atomic, ConceptGenome, GeneNode,
    GenomeConstraints, MacroNode, OpSpec, MACRO_PROMOTION_MIN_FITNESS,
};
pub use search::{ImaginationResult, ImaginatorConfig, ImaginatorEngine};

use crate::core::atomic_file::StagedFile;
use crate::core::logger;
use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

pub const DEFAULT_LAB_ROOT: &str = "knowledge_lab";
pub const DEFAULT_LAB_SHARDS_DIR: &str = "knowledge_lab/shards";
pub const DEFAULT_LAB_OUTPUTS_DIR: &str = "knowledge_lab/outputs";
pub const DEFAULT_LAB_MACROS_PATH: &str = "knowledge_lab/macros.jsonl";

/// Structured error returned by the Universal Imaginator (`Core.3.6.3-lab`).
/// Guarantees zero silent failures on isolation violations, artifact export, or lab shard/macro persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImaginationError {
    /// Target lab path (or any `.tmp`/`.bak`/`.bak.tmp` temp file) matches, enters, or redirects
    /// via symlink / NTFS junction into production `knowledge/`.
    LabIsolationViolation {
        target: PathBuf,
        resolved: Option<PathBuf>,
        reason: String,
    },
    /// Exporting or verifying a generated artifact (`.obj`, `.rs`, `.gd`) failed.
    ExportFailed { path: PathBuf, reason: String },
    /// Persisting a laboratory shard (`knowledge_lab/shards/`) or macros (`knowledge_lab/macros.jsonl`) failed.
    PersistFailed { path: PathBuf, reason: String },
    /// Invalid configuration or empty adapter seed set.
    InvalidConfig(String),
    /// General search failure inside `knowledge_lab/`.
    SearchFailed(String),
}

impl fmt::Display for ImaginationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LabIsolationViolation {
                target,
                resolved,
                reason,
            } => {
                if let Some(res) = resolved {
                    write!(
                        f,
                        "LabIsolationViolation: {reason} (objetivo='{}', resuelto='{}')",
                        target.display(),
                        res.display()
                    )
                } else {
                    write!(
                        f,
                        "LabIsolationViolation: {reason} (objetivo='{}')",
                        target.display()
                    )
                }
            }
            Self::ExportFailed { path, reason } => {
                write!(
                    f,
                    "ExportFailed: error exportando artefacto en '{}': {reason}",
                    path.display()
                )
            }
            Self::PersistFailed { path, reason } => {
                write!(
                    f,
                    "PersistFailed: error persistiendo datos de laboratorio en '{}': {reason}",
                    path.display()
                )
            }
            Self::InvalidConfig(msg) => write!(f, "InvalidConfig: {msg}"),
            Self::SearchFailed(msg) => write!(f, "SearchFailed: {msg}"),
        }
    }
}

impl std::error::Error for ImaginationError {}

impl From<ImaginationError> for String {
    fn from(err: ImaginationError) -> Self {
        err.to_string()
    }
}

/// Hard isolation boundary (`Core.3.6.3-lab`):
/// Blocks ANY lab write aimed at production `knowledge/` or its subpaths, including:
/// - lexical references or `..` traversals into `knowledge/`,
/// - canonical path equivalence to `./knowledge` or sibling `knowledge/` roots,
/// - symlinks and Windows NTFS junctions (`mklink /J`) on the target file, its parent, or any
///   `.tmp`/`.bak`/`.bak.tmp` temp file redirecting into `knowledge/` or outside the lab tree.
pub fn assert_strict_lab_path(path: &Path) -> Result<(), ImaginationError> {
    assert_lab_path_isolated_against(path, Some(Path::new("knowledge")))
}

/// Compatibility alias delegating directly to [`assert_strict_lab_path`].
pub fn assert_lab_path_isolated(path: &Path) -> Result<(), ImaginationError> {
    assert_strict_lab_path(path)
}

/// Explicit variant allowing callers/tests to supply a specific production `knowledge/` directory.
pub fn assert_lab_path_isolated_against(
    target_path: &Path,
    prod_knowledge_dir: Option<&Path>,
) -> Result<(), ImaginationError> {
    // 1. Raw lexical check before collapsing `..`
    if path_has_knowledge_segment(target_path) {
        return Err(ImaginationError::LabIsolationViolation {
            target: target_path.to_path_buf(),
            resolved: None,
            reason: "prohibido escribir en produccion 'knowledge/' desde Imaginator".to_string(),
        });
    }

    let abs_raw = make_absolute_preserving_components(target_path);
    let abs_norm = normalize_lexical_components(&abs_raw);

    // 2. Normalized lexical check (catches `knowledge_lab/../knowledge/outputs`)
    if path_has_knowledge_segment(&abs_norm) {
        return Err(ImaginationError::LabIsolationViolation {
            target: target_path.to_path_buf(),
            resolved: Some(abs_norm),
            reason: "la ruta normalizada atraviesa o entra en produccion 'knowledge/'".to_string(),
        });
    }

    // 3. Collect canonical production `knowledge/` roots (explicit arg + CWD + any sibling `knowledge/` along ancestors)
    let forbidden_roots = collect_canonical_production_roots(&abs_norm, prod_knowledge_dir);
    for forbidden in &forbidden_roots {
        if path_is_same_or_inside(&abs_norm, forbidden) {
            return Err(ImaginationError::LabIsolationViolation {
                target: target_path.to_path_buf(),
                resolved: Some(abs_norm),
                reason: format!(
                    "ruta coincide o cae dentro del directorio de produccion '{}'",
                    forbidden.display()
                ),
            });
        }
    }

    // 4. Inspect EVERY existing prefix of `abs_norm` for symlinks / Windows NTFS junctions / reparse points
    let mut cur = PathBuf::new();
    let mut entered_lab_tree = false;
    for comp in abs_norm.components() {
        cur.push(comp.as_os_str());
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy().to_ascii_lowercase();
            if s == "knowledge_lab" || s.starts_with("knowledge_lab_") {
                entered_lab_tree = true;
            }
        }

        if fs::symlink_metadata(&cur).is_ok() && is_symlink_or_ntfs_junction(&cur) {
            // Resolve link target lexically & canonically to detect redirect to production
            let raw_link = fs::read_link(&cur).ok().map(|lt| {
                if lt.is_absolute() {
                    normalize_lexical_components(&lt)
                } else {
                    let base = cur.parent().unwrap_or_else(|| Path::new("."));
                    normalize_lexical_components(&base.join(lt))
                }
            });
            let canon_link = fs::canonicalize(&cur).ok();

            for candidate in raw_link.iter().chain(canon_link.iter()) {
                if path_has_knowledge_segment(candidate)
                    || forbidden_roots
                        .iter()
                        .any(|f| path_is_same_or_inside(candidate, f))
                {
                    return Err(ImaginationError::LabIsolationViolation {
                        target: target_path.to_path_buf(),
                        resolved: Some(candidate.clone()),
                        reason: format!(
                            "symlink o union NTFS (junction) detectada en '{}' apuntando hacia produccion 'knowledge/'",
                            cur.display()
                        ),
                    });
                }
            }

            // Inside the lab tree OR on the exact target/parent path itself, forbid ANY symlink/junction unconditionally
            let is_target_or_parent =
                cur == abs_norm || abs_norm.parent().map(|p| p == cur).unwrap_or(false);
            if entered_lab_tree || is_target_or_parent {
                return Err(ImaginationError::LabIsolationViolation {
                    target: target_path.to_path_buf(),
                    resolved: canon_link.or(raw_link),
                    reason: format!(
                        "symlink o union NTFS (junction) prohibida en ruta de laboratorio '{}'",
                        cur.display()
                    ),
                });
            }
        }
    }

    // 5. Canonicalize deepest existing ancestor and re-attach remaining tail components
    if let Some(resolved_full) = canonicalize_with_nonexistent_tail(&abs_norm) {
        if path_has_knowledge_segment(&resolved_full)
            || forbidden_roots
                .iter()
                .any(|f| path_is_same_or_inside(&resolved_full, f))
        {
            return Err(ImaginationError::LabIsolationViolation {
                target: target_path.to_path_buf(),
                resolved: Some(resolved_full),
                reason: "la ruta canonica resuelta coincide o esta contenida dentro de produccion 'knowledge/'".to_string(),
            });
        }
    }

    Ok(())
}

fn append_path_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Artifacts can be regenerated. Shards and macros also retain the previous
/// version and must still match the snapshot used for the merge.
enum LabWrite<'a> {
    Artifact,
    WithBackup,
    Snapshot(Option<&'a [u8]>),
}

pub fn write_lab_file_atomic(
    target_path: &Path,
    bytes: &[u8],
    create_bak_if_exists: bool,
) -> Result<PathBuf, ImaginationError> {
    let policy = if create_bak_if_exists {
        LabWrite::WithBackup
    } else {
        LabWrite::Artifact
    };
    persist_lab_file(target_path, bytes, policy)
}

pub(super) fn replace_lab_snapshot(
    target_path: &Path,
    bytes: &[u8],
    previous: Option<&[u8]>,
) -> Result<PathBuf, ImaginationError> {
    persist_lab_file(target_path, bytes, LabWrite::Snapshot(previous))
}

fn persistence_error(path: &Path, message: impl fmt::Display) -> ImaginationError {
    ImaginationError::PersistFailed {
        path: path.to_owned(),
        reason: message.to_string(),
    }
}

fn stage_lab_file<'a>(path: &'a Path, bytes: &[u8]) -> Result<StagedFile<'a>, ImaginationError> {
    assert_strict_lab_path(path)?;
    StagedFile::write(path, bytes).map_err(|err| {
        if err.kind() == io::ErrorKind::AlreadyExists {
            ImaginationError::LabIsolationViolation {
                target: path.to_owned(),
                resolved: None,
                reason: "el temporal ya existe y no se puede reservar en exclusiva".into(),
            }
        } else {
            persistence_error(path, err)
        }
    })
}

fn persist_lab_file(
    target: &Path,
    bytes: &[u8],
    policy: LabWrite<'_>,
) -> Result<PathBuf, ImaginationError> {
    if bytes.is_empty() {
        return Err(persistence_error(target, "contenido vacío"));
    }

    let tmp = append_path_suffix(target, ".tmp");
    let bak = append_path_suffix(target, ".bak");
    let bak_tmp = append_path_suffix(target, ".bak.tmp");
    for path in [target, &tmp, &bak, &bak_tmp] {
        assert_strict_lab_path(path)?;
        match fs::symlink_metadata(path) {
            Ok(meta) if !meta.is_file() => {
                return Err(persistence_error(path, "se esperaba un archivo regular"));
            }
            Err(err) if err.kind() != io::ErrorKind::NotFound => {
                return Err(persistence_error(path, err));
            }
            _ => {}
        }
    }
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        assert_strict_lab_path(parent)?;
        fs::create_dir_all(parent).map_err(|e| persistence_error(parent, e))?;
        assert_strict_lab_path(parent)?;
    }

    // Reserving the same sibling name serializes cooperating writers. Never
    // truncate, reuse or clean up another writer's temp, even if it looks regular.
    let staged = stage_lab_file(&tmp, bytes)?;
    assert_strict_lab_path(target)?;
    if !matches!(policy, LabWrite::Artifact) {
        let current = match fs::read(target) {
            Ok(data) => Some(data),
            Err(err) if err.kind() == io::ErrorKind::NotFound => None,
            Err(err) => return Err(persistence_error(target, err)),
        };
        if let LabWrite::Snapshot(expected) = policy {
            if expected != current.as_deref() {
                return Err(persistence_error(
                    target,
                    "el archivo cambió durante la búsqueda, repite la operación",
                ));
            }
        }
        if let Some(old) = current {
            let backup = stage_lab_file(&bak_tmp, &old)?;
            assert_strict_lab_path(&bak_tmp)?;
            assert_strict_lab_path(&bak)?;
            backup
                .publish(&bak)
                .map_err(|e| persistence_error(&bak, e))?;
        }
    }

    assert_strict_lab_path(&tmp)?;
    assert_strict_lab_path(target)?;
    staged
        .publish(target)
        .map_err(|e| persistence_error(target, e))?;
    let meta = fs::symlink_metadata(target).map_err(|e| persistence_error(target, e))?;
    if !meta.is_file() || meta.len() != bytes.len() as u64 {
        return Err(persistence_error(
            target,
            "la verificación del archivo guardado falló",
        ));
    }
    Ok(target.to_owned())
}

/// Writes an exported artifact via [`write_lab_file_atomic`] with full isolation verification,
/// `flush()`, `sync_all()`, and post-write existence + non-zero size check.
pub fn write_lab_artifact_verified(out_path: &Path, bytes: &[u8]) -> Result<PathBuf, io::Error> {
    write_lab_file_atomic(out_path, bytes, false).map_err(|err| match err {
        ImaginationError::LabIsolationViolation { .. } => {
            io::Error::new(io::ErrorKind::PermissionDenied, err.to_string())
        }
        other => io::Error::other(other.to_string()),
    })
}

/// Records an Imaginator error cleanly to the main file logger and (ONLY if `lab_root` is isolated)
/// to `<lab_root>/lab_errors.log`. Never writes to production `knowledge/`.
pub fn log_lab_error(lab_root: &Path, msg: &str) {
    logger::log_error("imaginator", msg);
    let lab_log = lab_root.join("lab_errors.log");
    if assert_strict_lab_path(&lab_log).is_err() {
        return;
    }
    // Appending in place would also modify every hard link to a pre-existing log.
    let mut log = match fs::read(&lab_log) {
        Ok(log) => log,
        Err(err) if err.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(_) => return,
    };
    let _ = writeln!(log, "[{}] ERROR {msg}", chrono::Utc::now().to_rfc3339());
    let _ = write_lab_file_atomic(&lab_log, &log, false);
}

fn make_absolute_preserving_components(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

fn normalize_lexical_components(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(seg) => out.push(seg),
        }
    }
    out
}

fn normalize_for_compare(path: &Path) -> String {
    let mut s = path.to_string_lossy().replace('\\', "/");
    if let Some(rest) = s.strip_prefix("//?/UNC/") {
        s = format!("//{rest}");
    } else if let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_string();
    }
    while s.ends_with('/') && s.len() > 1 {
        s.pop();
    }
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s
    }
}

fn path_has_knowledge_segment(path: &Path) -> bool {
    let norm = normalize_for_compare(path);
    norm.split('/')
        .any(|seg| seg.eq_ignore_ascii_case("knowledge"))
}

fn path_is_same_or_inside(candidate: &Path, forbidden_root: &Path) -> bool {
    let c = normalize_for_compare(candidate);
    let f = normalize_for_compare(forbidden_root);
    if f.is_empty() {
        return false;
    }
    c == f || c.starts_with(&format!("{f}/"))
}

fn collect_canonical_production_roots(
    abs_target: &Path,
    explicit_prod: Option<&Path>,
) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut roots = Vec::new();
    let mut candidates: Vec<PathBuf> = Vec::new();

    if let Some(p) = explicit_prod {
        candidates.push(make_absolute_preserving_components(p));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("knowledge"));
    }
    for anc in abs_target.ancestors() {
        if anc.as_os_str().is_empty() {
            continue;
        }
        let sibling = anc.join("knowledge");
        if sibling.exists() {
            candidates.push(sibling);
        }
    }

    for cand in candidates {
        if let Ok(canon) = fs::canonicalize(&cand) {
            let key = normalize_for_compare(&canon);
            if seen.insert(key) {
                roots.push(canon);
            }
        }
    }
    roots
}

/// Detects POSIX/Windows symlinks AND Windows NTFS junctions (`mklink /J` / mount points)
/// WITHOUT false-positiving on OneDrive cloud-sync placeholder reparse points.
fn is_symlink_or_ntfs_junction(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return true;
    }
    // `fs::read_link` succeeds for both symlinks AND Windows NTFS junctions (`IO_REPARSE_TAG_MOUNT_POINT`),
    // while returning Err for normal directories and OneDrive cloud placeholders (`IO_REPARSE_TAG_CLOUD_*`).
    if fs::read_link(path).is_ok() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            if let Ok(canon) = fs::canonicalize(path) {
                if normalize_for_compare(&canon) != normalize_for_compare(path) {
                    return true;
                }
            }
        }
    }
    false
}

fn canonicalize_with_nonexistent_tail(abs_path: &Path) -> Option<PathBuf> {
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = abs_path.to_path_buf();
    loop {
        if probe.exists() {
            let mut base = fs::canonicalize(&probe).ok()?;
            for seg in tail.into_iter().rev() {
                base.push(seg);
            }
            return Some(normalize_lexical_components(&base));
        }
        let name = probe.file_name()?.to_os_string();
        tail.push(name);
        if !probe.pop() {
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mind::{CausalGraph, ConceptNode};
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_lab_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("doto_imaginator_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn determinism_same_seed_and_goal_produces_exact_same_genome_and_score() {
        let dir1 = unique_lab_dir("det1");
        let dir2 = unique_lab_dir("det2");
        let graph = CausalGraph::new();
        let adapter = AstLogicAdapter;

        let cfg1 = ImaginatorConfig {
            seed: 1337,
            generations: 6,
            population_size: 16,
            mcts_iterations: 10,
            max_threads: 2,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: dir1.join("knowledge_lab"),
            node_id: "lab_det".to_string(),
            export_best: false,
        };
        let cfg2 = ImaginatorConfig {
            lab_root: dir2.join("knowledge_lab"),
            ..cfg1.clone()
        };

        let r1 = ImaginatorEngine::new(cfg1)
            .unwrap()
            .imagine(&adapter, &graph, "formula cuadratica")
            .unwrap();
        let r2 = ImaginatorEngine::new(cfg2)
            .unwrap()
            .imagine(&adapter, &graph, "formula cuadratica")
            .unwrap();

        assert_eq!(r1.best_genome, r2.best_genome);
        assert_eq!(r1.raw_score.to_bits(), r2.raw_score.to_bits());
        assert_eq!(r1.report, r2.report);
        assert!(r1.raw_score > 0.4);

        let _ = fs::remove_dir_all(&dir1);
        let _ = fs::remove_dir_all(&dir2);
    }

    #[test]
    fn universality_same_engine_solves_sdf_3d_obj_and_ast_logic_rs() {
        let dir = unique_lab_dir("univ");
        let lab_root = dir.join("knowledge_lab");

        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "busto estilizado",
            "sdf_base",
            vec!["simetria bilateral".into()],
            "silueta organica",
            "lab://seed",
            "lab_test",
        ));

        let cfg = ImaginatorConfig {
            seed: 77,
            generations: 6,
            population_size: 14,
            mcts_iterations: 8,
            max_threads: 2,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_univ".to_string(),
            export_best: true,
        };
        let engine = ImaginatorEngine::new(cfg).unwrap();

        // 1. Domain 1: 3D Procedural SDF -> real valid `.obj` with vertices, normals, and faces
        let sdf_adapter = Sdf3dAdapter::default();
        let res_3d = engine
            .imagine(&sdf_adapter, &graph, "busto organico simetrico")
            .unwrap();
        assert!(
            res_3d.raw_score > 0.55,
            "Score 3D demasiado bajo: {:.3} ({})",
            res_3d.raw_score,
            res_3d.report.summary
        );
        let obj_path = res_3d
            .exported_artifact
            .expect("Debe exportar archivo .obj");
        assert!(obj_path.is_file());
        assert_eq!(obj_path.extension().and_then(|e| e.to_str()), Some("obj"));
        let obj_txt = fs::read_to_string(&obj_path).unwrap();
        let v_count = obj_txt.lines().filter(|l| l.starts_with("v ")).count();
        let f_count = obj_txt.lines().filter(|l| l.starts_with("f ")).count();
        assert!(
            v_count >= 24,
            "OBJ debe tener vertices reales (obtuvo {v_count})"
        );
        assert!(
            f_count >= 24,
            "OBJ debe tener caras reales (obtuvo {f_count})"
        );

        // 2. Domain 2: AST Logic Synthesis -> real valid `.rs` passing test cases
        let ast_adapter = AstLogicAdapter;
        let res_ast = engine
            .imagine(&ast_adapter, &graph, "filtro de interpolacion lineal")
            .unwrap();
        assert!(
            res_ast.raw_score > 0.70,
            "Score AST demasiado bajo: {:.3} ({})",
            res_ast.raw_score,
            res_ast.report.summary
        );
        let rs_path = res_ast
            .exported_artifact
            .expect("Debe exportar archivo .rs");
        assert!(rs_path.is_file());
        assert_eq!(rs_path.extension().and_then(|e| e.to_str()), Some("rs"));
        let rs_txt = fs::read_to_string(&rs_path).unwrap();
        assert!(rs_txt.contains("pub fn synthesized_rule("));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn anti_cheat_rejects_solitary_3d_primitive_and_trivial_constant_ast_and_blocks_macro_promotion(
    ) {
        // 1. Solitary 3D sphere without composition MUST fail `validate_rules`
        let sdf = Sdf3dAdapter::default();
        let solitary_sphere = ConceptGenome::new(
            "sdf_3d",
            vec![GeneNode {
                id: 1,
                op_type: "sdf_sphere".into(),
                params: vec![0.0, 0.0, 0.0, 0.5],
                symbols: vec![],
                inputs: vec![],
                causal_sources: vec![],
                origin_node: "test".into(),
            }],
            1,
            "test",
        );
        let art_3d = sdf.decode(&solitary_sphere).unwrap();
        let err_3d = sdf.validate_rules(&art_3d).unwrap_err();
        assert_eq!(err_3d.rule, "no_solitary_primitive");

        // 2. Trivial constant AST & division-by-zero AST MUST fail `validate_rules`
        let ast = AstLogicAdapter;
        let const_ast = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_const".into(),
                    params: vec![2.0],
                    symbols: vec!["cuadratica".into()],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_const".into(),
                    params: vec![3.0],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_add".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
            ],
            3,
            "test",
        );
        let art_const = ast.decode(&const_ast).unwrap();
        let err_const = ast.validate_rules(&art_const).unwrap_err();
        assert_eq!(err_const.rule, "no_constant_expression");

        let div_zero_ast = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec!["cuadratica".into()],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_sub".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 1],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_div".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
            ],
            3,
            "test",
        );
        let art_div0 = ast.decode(&div_zero_ast).unwrap();
        let err_div0 = ast.validate_rules(&art_div0).unwrap_err();
        assert_eq!(err_div0.rule, "no_div_by_zero");

        // 3. Sub-threshold / rejected candidates MUST NEVER be promoted to MacroNode
        let macros = extract_recurring_macros(
            "ast_logic",
            &[(const_ast.clone(), 0.0), (div_zero_ast.clone(), 0.50)],
        );
        assert!(macros.is_empty());
    }

    #[test]
    fn isolation_guard_blocks_production_knowledge_and_engine_only_writes_knowledge_lab() {
        assert!(assert_lab_path_isolated(Path::new("knowledge/causal_graph.jsonl")).is_err());
        assert!(assert_lab_path_isolated(Path::new("knowledge/shards/pc_1.jsonl")).is_err());
        assert!(assert_lab_path_isolated(Path::new("knowledge_lab/macros.jsonl")).is_ok());

        let workspace = unique_lab_dir("iso");
        let prod_dir = workspace.join("knowledge");
        fs::create_dir_all(&prod_dir).unwrap();
        let sentinel = prod_dir.join("sentinel.json");
        fs::write(&sentinel, b"{\"untouched\":true}").unwrap();

        // Attempting to initialize ImaginatorEngine inside `knowledge/` MUST fail
        let bad_cfg = ImaginatorConfig {
            lab_root: prod_dir.clone(),
            ..ImaginatorConfig::default()
        };
        assert!(ImaginatorEngine::new(bad_cfg).is_err());

        // Running inside `knowledge_lab/` leaves sibling `knowledge/` 100% untouched
        let lab_root = workspace.join("knowledge_lab");
        let good_cfg = ImaginatorConfig {
            seed: 9,
            generations: 4,
            population_size: 10,
            mcts_iterations: 6,
            max_threads: 2,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_iso".to_string(),
            export_best: true,
        };
        let graph = CausalGraph::new();
        let res = ImaginatorEngine::new(good_cfg)
            .unwrap()
            .imagine(&AstLogicAdapter, &graph, "interpolacion lineal")
            .unwrap();

        assert!(res.exported_artifact.unwrap().starts_with(&lab_root));
        assert!(res.lab_shard_path.unwrap().starts_with(&lab_root));

        // Verify sibling `knowledge/` still contains ONLY the untouched sentinel file
        let prod_entries: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(prod_entries, vec![sentinel.clone()]);
        assert_eq!(
            fs::read_to_string(&sentinel).unwrap(),
            "{\"untouched\":true}"
        );

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v361_evaluate_directly_returns_exact_zero_for_invalid_sdf_3d_and_ast_logic() {
        // 1. Invalid SDF 3D artifact (solitary primitive) passed DIRECTLY to `Sdf3dAdapter::evaluate()`
        let sdf = Sdf3dAdapter::default();
        let solitary_sphere = ConceptGenome::new(
            "sdf_3d",
            vec![GeneNode {
                id: 1,
                op_type: "sdf_sphere".into(),
                params: vec![0.0, 0.0, 0.0, 0.5],
                symbols: vec![],
                inputs: vec![],
                causal_sources: vec![],
                origin_node: "test".into(),
            }],
            1,
            "test",
        );
        let art_3d = sdf.decode(&solitary_sphere).unwrap();
        assert!(sdf.validate_rules(&art_3d).is_err());
        let rep_3d = sdf.evaluate(&art_3d, "busto organico simetrico");
        assert_eq!(
            rep_3d.score, 0.0,
            "Sdf3dAdapter::evaluate() MUST return exact 0.0 for rule-violating candidate, got {}",
            rep_3d.score
        );
        assert!(
            rep_3d.metrics.values().all(|&v| v == 0.0),
            "All sub-metrics must be 0.0 on invalid 3D artifact: {:?}",
            rep_3d.metrics
        );
        assert!(rep_3d.summary.contains("no_solitary_primitive"));

        // 2. Invalid AST Logic artifacts (constant expression + div-by-zero) passed DIRECTLY to `AstLogicAdapter::evaluate()`
        let ast = AstLogicAdapter;
        let const_ast = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_const".into(),
                    params: vec![1.0],
                    symbols: vec!["interpolacion lineal".into()],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_const".into(),
                    params: vec![2.0],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_add".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
            ],
            3,
            "test",
        );
        let art_const = ast.decode(&const_ast).unwrap();
        assert!(ast.validate_rules(&art_const).is_err());
        let rep_const = ast.evaluate(&art_const, "interpolacion lineal");
        assert_eq!(
            rep_const.score, 0.0,
            "AstLogicAdapter::evaluate() MUST return exact 0.0 for constant AST, got {}",
            rep_const.score
        );
        assert!(
            rep_const.metrics.values().all(|&v| v == 0.0),
            "All sub-metrics must be 0.0 on invalid constant AST: {:?}",
            rep_const.metrics
        );
        assert!(rep_const.summary.contains("no_constant_expression"));

        let div_zero_ast = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec!["cuadratica".into()],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_sub".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 1],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_div".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "test".into(),
                },
            ],
            3,
            "test",
        );
        let art_div0 = ast.decode(&div_zero_ast).unwrap();
        assert!(ast.validate_rules(&art_div0).is_err());
        let rep_div0 = ast.evaluate(&art_div0, "cuadratica");
        assert_eq!(
            rep_div0.score, 0.0,
            "AstLogicAdapter::evaluate() MUST return exact 0.0 for div-by-zero AST, got {}",
            rep_div0.score
        );
        assert!(
            rep_div0.metrics.values().all(|&v| v == 0.0),
            "All sub-metrics must be 0.0 on div-by-zero AST: {:?}",
            rep_div0.metrics
        );
        assert!(rep_div0.summary.contains("no_div_by_zero"));
    }

    #[test]
    fn regression_v361_strict_determinism_independent_of_prior_macros_and_thread_count() {
        let dir = unique_lab_dir("det_v361");
        let lab_root = dir.join("knowledge_lab");
        let macros_path = lab_root.join("macros.jsonl");
        let graph = CausalGraph::new();
        let adapter = AstLogicAdapter;

        // Run 1: empty `knowledge_lab/macros.jsonl`, 1 thread, deterministic mode (budget_ms=None, use_saved_macros=false)
        assert!(!macros_path.exists());
        let cfg1 = ImaginatorConfig {
            seed: 202604,
            generations: 6,
            population_size: 16,
            mcts_iterations: 10,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_det_v361".to_string(),
            export_best: true,
        };
        let r1 = ImaginatorEngine::new(cfg1)
            .unwrap()
            .imagine(&adapter, &graph, "formula de gravedad proyectil")
            .unwrap();
        let art1_path = r1
            .exported_artifact
            .clone()
            .expect("Run 1 debe exportar artefacto");
        let art1_bytes = fs::read(&art1_path).unwrap();

        // Inject extra saved macros into `knowledge_lab/macros.jsonl` between runs!
        let extra_macro = MacroNode {
            macro_id: "macro_injected_noise_999".to_string(),
            domain: "ast_logic".to_string(),
            canonical_signature: "ast_mul(ast_var_x,ast_const:950)".to_string(),
            nodes: vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "injected".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_const".into(),
                    params: vec![9.5],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "injected".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_mul".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "injected".into(),
                },
            ],
            root_id: 3,
            avg_fitness: 0.91,
            occurrence_count: 5,
            created_at: "2026-01-01T00:00:00Z".to_string(),
        };
        save_macros_jsonl_atomic(&macros_path, &[extra_macro]).unwrap();
        assert!(macros_path.is_file());

        // Run 2: SAME seed & goal, DIFFERENT thread count (4 threads instead of 1) + extra macros now on disk
        let cfg2 = ImaginatorConfig {
            seed: 202604,
            generations: 6,
            population_size: 16,
            mcts_iterations: 10,
            max_threads: 4,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_det_v361".to_string(),
            export_best: true,
        };
        let r2 = ImaginatorEngine::new(cfg2)
            .unwrap()
            .imagine(&adapter, &graph, "formula de gravedad proyectil")
            .unwrap();
        let art2_path = r2
            .exported_artifact
            .clone()
            .expect("Run 2 debe exportar artefacto");
        let art2_bytes = fs::read(&art2_path).unwrap();

        // Bit-for-bit equality across genome, raw_score, evaluation report, and exported artifact bytes
        assert_eq!(r1.best_genome, r2.best_genome);
        assert_eq!(r1.raw_score.to_bits(), r2.raw_score.to_bits());
        assert_eq!(r1.report, r2.report);
        assert_eq!(r1.generations_completed, r2.generations_completed);
        assert_eq!(r1.mcts_expansions, r2.mcts_expansions);
        assert_eq!(art1_bytes, art2_bytes);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn regression_v362_lab_isolation_blocks_ntfs_junction_symlink_and_canonical_alias_to_knowledge()
    {
        let workspace = unique_lab_dir("junction_v362");
        let prod_dir = workspace.join("knowledge");
        fs::create_dir_all(&prod_dir).unwrap();
        let sentinel = prod_dir.join("prod_sentinel.jsonl");
        fs::write(&sentinel, b"{\"prod\":true}\n").unwrap();

        // Case 1: Canonical traversal `knowledge_lab/../knowledge/outputs`
        let traversal = workspace
            .join("knowledge_lab_safe")
            .join("..")
            .join("knowledge")
            .join("outputs");
        let err_trav = assert_lab_path_isolated_against(&traversal, Some(&prod_dir))
            .expect_err("La ruta canonica equivalente dentro de knowledge/ debe fallar");
        assert!(matches!(
            err_trav,
            ImaginationError::LabIsolationViolation { .. }
        ));

        // Case 2: Real Windows NTFS junction (`mklink /J`) or Unix symlink pointing `knowledge_lab -> knowledge`
        let lab_junction = workspace.join("knowledge_lab");
        #[cfg(windows)]
        let link_created = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &lab_junction.to_string_lossy(),
                &prod_dir.to_string_lossy(),
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        #[cfg(unix)]
        let link_created = std::os::unix::fs::symlink(&prod_dir, &lab_junction).is_ok();

        assert!(
            link_created,
            "Debe poder crear union NTFS / symlink en directorio temporal para probar aislamiento"
        );

        // Engine initialization MUST abort with `LabIsolationViolation` without writing anything
        let bad_cfg = ImaginatorConfig {
            seed: 42,
            generations: 2,
            population_size: 8,
            mcts_iterations: 4,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_junction.clone(),
            node_id: "lab_junc".to_string(),
            export_best: true,
        };
        let eng_err = match ImaginatorEngine::new(bad_cfg) {
            Ok(_) => panic!("ImaginatorEngine::new debe rechazar knowledge_lab -> knowledge"),
            Err(e) => e,
        };
        assert!(
            matches!(eng_err, ImaginationError::LabIsolationViolation { .. }),
            "Se esperaba LabIsolationViolation, obtuvo: {eng_err}"
        );

        // Case 3: Subdirectory junction `knowledge_lab_real/outputs -> knowledge`
        let lab_real = workspace.join("knowledge_lab_real");
        fs::create_dir_all(&lab_real).unwrap();
        let outputs_junction = lab_real.join("outputs");
        #[cfg(windows)]
        let sub_link_created = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &outputs_junction.to_string_lossy(),
                &prod_dir.to_string_lossy(),
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        #[cfg(unix)]
        let sub_link_created = std::os::unix::fs::symlink(&prod_dir, &outputs_junction).is_ok();
        assert!(sub_link_created);

        let sub_cfg = ImaginatorConfig {
            seed: 42,
            generations: 2,
            population_size: 8,
            mcts_iterations: 4,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_real.clone(),
            node_id: "lab_sub_junc".to_string(),
            export_best: true,
        };
        let engine_sub = ImaginatorEngine::new(sub_cfg).unwrap();
        let run_err = engine_sub
            .imagine(&AstLogicAdapter, &CausalGraph::new(), "interpolacion lineal")
            .expect_err("imagine() debe abortar con LabIsolationViolation si outputs/ es una union NTFS hacia knowledge/");
        assert!(
            matches!(run_err, ImaginationError::LabIsolationViolation { .. }),
            "Se esperaba LabIsolationViolation en sub-junction outputs/, obtuvo: {run_err}"
        );

        // Verify production `knowledge/` contains ONLY the untouched sentinel file (0 files created/modified)
        let prod_entries: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(prod_entries, vec![sentinel.clone()]);
        assert_eq!(fs::read_to_string(&sentinel).unwrap(), "{\"prod\":true}\n");

        // Clean up junctions safely before removing temp workspace
        #[cfg(windows)]
        {
            let _ = fs::remove_dir(&outputs_junction);
            let _ = fs::remove_dir(&lab_junction);
        }
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v362_export_artifact_failure_propagates_explicit_error_never_silent_success() {
        let workspace = unique_lab_dir("export_fail_v362");
        let lab_root = workspace.join("knowledge_lab");
        fs::create_dir_all(&lab_root).unwrap();

        // Create a REGULAR FILE at `knowledge_lab/outputs` so `create_dir_all` / `export_artifact` MUST fail!
        let blocking_file = lab_root.join("outputs");
        fs::write(&blocking_file, b"bloqueo_intencional_no_es_directorio").unwrap();

        let cfg = ImaginatorConfig {
            seed: 42,
            generations: 3,
            population_size: 10,
            mcts_iterations: 6,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_exp_fail".to_string(),
            export_best: true,
        };

        // 1. SDF 3D `.obj` export failure MUST return Err(ExportFailed), NEVER Ok(...)
        let err_3d = ImaginatorEngine::new(cfg.clone())
            .unwrap()
            .imagine(
                &Sdf3dAdapter::default(),
                &CausalGraph::new(),
                "busto organico",
            )
            .expect_err("Fallo al exportar .obj debe propagar Err(ExportFailed), nunca Ok");
        assert!(
            matches!(err_3d, ImaginationError::ExportFailed { .. }),
            "Se esperaba ExportFailed en SDF 3D, obtuvo: {err_3d}"
        );

        // 2. AST Logic `.rs` export failure MUST also return Err(ExportFailed), NEVER Ok(...)
        let err_ast = ImaginatorEngine::new(cfg)
            .unwrap()
            .imagine(
                &AstLogicAdapter,
                &CausalGraph::new(),
                "interpolacion lineal",
            )
            .expect_err("Fallo al exportar .rs debe propagar Err(ExportFailed), nunca Ok");
        assert!(
            matches!(err_ast, ImaginationError::ExportFailed { .. }),
            "Se esperaba ExportFailed en AST Logic, obtuvo: {err_ast}"
        );

        // 3. CLI `run_imagina_cli_isolated` MUST also return Err(...) so `--once` exits non-zero
        let prod_dir = workspace.join("knowledge");
        let cli_tokens = vec![
            "imagina".into(),
            "3d".into(),
            "busto organico".into(),
            "--generaciones".into(),
            "3".into(),
            "--semilla".into(),
            "42".into(),
        ];
        let cli_err =
            crate::cli::run_imagina_cli_isolated(&cli_tokens, &prod_dir, &lab_root, "test")
                .expect_err("La CLI debe devolver error explicito cuando export_artifact falla");
        assert!(
            cli_err.contains("ExportFailed"),
            "El error CLI debe identificar ExportFailed: {cli_err}"
        );

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn hard_linked_temporaries_never_truncate_production_or_rotate_backups() {
        let dir = unique_lab_dir("hardlink");
        let prod = dir.join("knowledge/causal_graph.jsonl");
        let target = dir.join("knowledge_lab/shards/node.jsonl");
        fs::create_dir_all(prod.parent().unwrap()).unwrap();
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::write(&prod, b"production").unwrap();
        fs::write(&target, b"local").unwrap();
        let backup = append_path_suffix(&target, ".bak");
        fs::write(&backup, b"backup").unwrap();
        for suffix in [".tmp", ".bak.tmp"] {
            let alias = append_path_suffix(&target, suffix);
            fs::hard_link(&prod, &alias).unwrap();
            assert!(matches!(
                write_lab_file_atomic(&target, b"new", true),
                Err(ImaginationError::LabIsolationViolation { .. })
            ));
            assert_eq!(fs::read(&prod).unwrap(), b"production");
            assert_eq!(fs::read(&alias).unwrap(), b"production");
            assert_eq!(fs::read(&target).unwrap(), b"local");
            assert_eq!(fs::read(&backup).unwrap(), b"backup");
            fs::remove_file(alias).unwrap();
        }
        // Replacing a destination entry must not modify other names for the same file.
        let output = dir.join("knowledge_lab/output.obj");
        fs::hard_link(&prod, &output).unwrap();
        write_lab_artifact_verified(&output, b"mesh").unwrap();
        assert_eq!(fs::read(&prod).unwrap(), b"production");
        assert_eq!(fs::read(&output).unwrap(), b"mesh");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn stale_lab_snapshot_cannot_overwrite_a_newer_result() {
        let dir = unique_lab_dir("snapshot");
        let path = dir.join("knowledge_lab/macros.jsonl");
        replace_lab_snapshot(&path, b"first", None).unwrap();
        replace_lab_snapshot(&path, b"second", Some(b"first")).unwrap();
        for stale in [None, Some(b"first".as_slice())] {
            assert!(matches!(
                replace_lab_snapshot(&path, b"stale", stale),
                Err(ImaginationError::PersistFailed { .. })
            ));
            assert!(!append_path_suffix(&path, ".tmp").exists());
            assert_eq!(fs::read(&path).unwrap(), b"second");
            assert_eq!(
                fs::read(append_path_suffix(&path, ".bak")).unwrap(),
                b"first"
            );
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn regression_v363_temp_files_tmp_and_bak_tmp_junctions_abort_with_lab_isolation_violation() {
        let workspace = unique_lab_dir("tmp_bak_junc_v363");
        let prod_dir = workspace.join("knowledge");
        let lab_root = workspace.join("knowledge_lab");
        let shards_dir = lab_root.join("shards");
        fs::create_dir_all(&prod_dir).unwrap();
        fs::create_dir_all(&shards_dir).unwrap();

        let prod_sentinel = prod_dir.join("causal_graph.jsonl");
        fs::write(&prod_sentinel, b"{\"prod_intact\":true}\n").unwrap();

        // Case A: NTFS junction / symlink planted at `<shard>.jsonl.tmp -> knowledge/`
        let shard_tmp_case = shards_dir.join("lab_tmp_guard.jsonl");
        let planted_tmp = append_path_suffix(&shard_tmp_case, ".tmp");
        #[cfg(windows)]
        let tmp_link_ok = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &planted_tmp.to_string_lossy(),
                &prod_dir.to_string_lossy(),
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        #[cfg(unix)]
        let tmp_link_ok = std::os::unix::fs::symlink(&prod_dir, &planted_tmp).is_ok();
        assert!(tmp_link_ok, "Debe poder crear junction/symlink en .tmp");

        let err_tmp = write_lab_file_atomic(&shard_tmp_case, b"{\"lab\":1}\n", true)
            .expect_err("Debe abortar con LabIsolationViolation si .tmp es un symlink/junction hacia knowledge/");
        assert!(
            matches!(err_tmp, ImaginationError::LabIsolationViolation { .. }),
            "Se esperaba LabIsolationViolation en .tmp, obtuvo: {err_tmp}"
        );

        // Also verify full ImaginatorEngine aborts with LabIsolationViolation when shard `.tmp` is a junction!
        let cfg_tmp = ImaginatorConfig {
            seed: 42,
            generations: 2,
            population_size: 8,
            mcts_iterations: 4,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_tmp_guard".to_string(),
            export_best: false,
        };
        let eng_err_tmp = ImaginatorEngine::new(cfg_tmp)
            .unwrap()
            .imagine(&AstLogicAdapter, &CausalGraph::new(), "interpolacion lineal")
            .expect_err("ImaginatorEngine debe abortar con LabIsolationViolation cuando shard .tmp es junction");
        assert!(
            matches!(eng_err_tmp, ImaginationError::LabIsolationViolation { .. }),
            "Se esperaba LabIsolationViolation en engine (.tmp), obtuvo: {eng_err_tmp}"
        );

        // Case B: Existing shard + NTFS junction / symlink planted at `<shard>.jsonl.bak.tmp -> knowledge/`
        let shard_bak_case = shards_dir.join("lab_bak_guard.jsonl");
        write_lab_file_atomic(&shard_bak_case, b"{\"existing\":1}\n", false).unwrap();
        let planted_bak_tmp = append_path_suffix(&shard_bak_case, ".bak.tmp");
        #[cfg(windows)]
        let bak_link_ok = std::process::Command::new("cmd")
            .args([
                "/C",
                "mklink",
                "/J",
                &planted_bak_tmp.to_string_lossy(),
                &prod_dir.to_string_lossy(),
            ])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        #[cfg(unix)]
        let bak_link_ok = std::os::unix::fs::symlink(&prod_dir, &planted_bak_tmp).is_ok();
        assert!(bak_link_ok, "Debe poder crear junction/symlink en .bak.tmp");

        let err_bak_tmp = write_lab_file_atomic(&shard_bak_case, b"{\"updated\":2}\n", true)
            .expect_err("Debe abortar con LabIsolationViolation si .bak.tmp es un symlink/junction hacia knowledge/");
        assert!(
            matches!(err_bak_tmp, ImaginationError::LabIsolationViolation { .. }),
            "Se esperaba LabIsolationViolation en .bak.tmp, obtuvo: {err_bak_tmp}"
        );

        // Verify production `knowledge/` stayed 100% untouched (zero new/modified files)
        let prod_entries: Vec<PathBuf> = fs::read_dir(&prod_dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        assert_eq!(prod_entries, vec![prod_sentinel.clone()]);
        assert_eq!(
            fs::read_to_string(&prod_sentinel).unwrap(),
            "{\"prod_intact\":true}\n"
        );

        #[cfg(windows)]
        {
            let _ = fs::remove_dir(&planted_tmp);
            let _ = fs::remove_dir(&planted_bak_tmp);
        }
        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v363_lab_shard_persist_failure_propagates_explicit_error_in_engine_and_cli() {
        let workspace = unique_lab_dir("shard_fail_v363");
        let prod_dir = workspace.join("knowledge");
        let lab_root = workspace.join("knowledge_lab");
        let shards_dir = lab_root.join("shards");
        fs::create_dir_all(&shards_dir).unwrap();

        // Force shard write failure: place a DIRECTORY at the exact shard file path `lab_pc_fail.jsonl`!
        let blocking_shard_dir = shards_dir.join("lab_pc_fail.jsonl");
        fs::create_dir_all(&blocking_shard_dir).unwrap();

        let cfg = ImaginatorConfig {
            seed: 42,
            generations: 3,
            population_size: 10,
            mcts_iterations: 6,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: lab_root.clone(),
            node_id: "lab_pc_fail".to_string(),
            export_best: true,
        };

        // 1. ImaginatorEngine MUST return Err(PersistFailed), NEVER Ok(...)
        let eng_err = ImaginatorEngine::new(cfg)
            .unwrap()
            .imagine(
                &AstLogicAdapter,
                &CausalGraph::new(),
                "interpolacion lineal",
            )
            .expect_err(
                "Fallo al guardar shard en knowledge_lab/shards/ debe propagar Err(PersistFailed)",
            );
        assert!(
            matches!(eng_err, ImaginationError::PersistFailed { .. }),
            "Se esperaba PersistFailed al fallar guardado de shard, obtuvo: {eng_err}"
        );

        // 2. CLI `run_imagina_cli_isolated` MUST also return Err(...) so `--once` exits non-zero
        let cli_tokens = vec![
            "imagina".into(),
            "logic".into(),
            "interpolacion lineal".into(),
            "--generaciones".into(),
            "3".into(),
            "--semilla".into(),
            "42".into(),
        ];
        let cli_err =
            crate::cli::run_imagina_cli_isolated(&cli_tokens, &prod_dir, &lab_root, "pc_fail")
                .expect_err(
                    "La CLI debe devolver Err (exit code != 0) cuando falla la escritura del shard",
                );
        assert!(
            cli_err.contains("PersistFailed"),
            "El error CLI debe identificar PersistFailed: {cli_err}"
        );

        let _ = fs::remove_dir_all(&workspace);
    }

    #[test]
    fn regression_v365_exported_obj_header_contains_exact_doto_version() {
        let dir = unique_lab_dir("obj_ver_v365");
        let lab_root = dir.join("knowledge_lab");
        let cfg = ImaginatorConfig {
            seed: 42,
            generations: 3,
            population_size: 10,
            mcts_iterations: 6,
            max_threads: 1,
            budget_ms: None,
            use_saved_macros: false,
            lab_root,
            node_id: "lab_obj_ver".to_string(),
            export_best: true,
        };

        let res = ImaginatorEngine::new(cfg)
            .unwrap()
            .imagine(&Sdf3dAdapter::default(), &CausalGraph::new(), "busto organico")
            .unwrap();
        let obj_path = res.exported_artifact.expect("Debe exportar archivo .obj");
        let obj_text = fs::read_to_string(&obj_path).unwrap();
        let first_line = obj_text.lines().next().unwrap_or("");
        assert_eq!(crate::core::DOTO_VERSION, "Core.3.9.7-lab");
        assert!(
            first_line.contains(crate::core::DOTO_VERSION),
            "Cabecera .obj debe contener exactamente '{}' (obtuvo: '{}')",
            crate::core::DOTO_VERSION,
            first_line
        );

        let _ = fs::remove_dir_all(&dir);
    }
}

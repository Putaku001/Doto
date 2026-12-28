//! **Hybrid MCTS (UCB1) + Parallel Evolution (`rayon`) Search Engine (`search.rs`)**
//!
//! Operates purely against `DomainAdapter` with zero domain-specific assumptions:
//! - Phase 1 (MCTS with UCB1): explores promising compositional routes from `CausalGraph` seeds.
//! - Phase 2 (Parallel Evolution via `rayon`): evaluates populations in parallel under a bounded
//!   thread pool (`max_threads`) and wall-clock budget (`budget_ms`), with elitism, tournament
//!   selection, crossover, mutation, novelty pressure, and `MacroNode` compression.
//! - Strictly deterministic: identical `seed` + `goal` + `CausalGraph` -> identical genome & score.

use crate::core::imaginator::adapter::{DomainAdapter, EvaluationReport};
use crate::core::imaginator::genome::{
    extract_recurring_macros, read_lab_jsonl, save_macros_jsonl_atomic, try_load_macros_jsonl,
    ConceptGenome, GenomeConstraints, MacroNode, MACRO_PROMOTION_MIN_FITNESS,
};
use crate::core::imaginator::{
    assert_strict_lab_path, log_lab_error, persistence_error, replace_lab_snapshot,
    ImaginationError,
};
use crate::core::logger;
use crate::core::mind::causal_graph::validate_jsonl_strict;
use crate::core::mind::{CausalGraph, ConceptNode};
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ImaginatorConfig {
    pub seed: u64,
    pub generations: usize,
    pub population_size: usize,
    pub mcts_iterations: usize,
    pub max_threads: usize,
    /// Optional wall-clock limit. `None` by default so search stops strictly on fixed iteration/generation
    /// counts, guaranteeing 100% bit-for-bit reproducibility independent of CPU load or wall clock.
    pub budget_ms: Option<u64>,
    /// Whether to load previously saved macros from `knowledge_lab/macros.jsonl` at startup.
    /// `false` by default for strict cross-run reproducibility with the same `--semilla`.
    pub use_saved_macros: bool,
    pub lab_root: PathBuf,
    pub node_id: String,
    pub export_best: bool,
}

impl Default for ImaginatorConfig {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Reserve headroom so laptop UI & Blender stay responsive during parallel search
        let safe_threads = (cpus / 2).clamp(2, 6);
        Self {
            seed: 42,
            generations: 12,
            population_size: 24,
            mcts_iterations: 24,
            max_threads: safe_threads,
            budget_ms: None,
            use_saved_macros: false,
            lab_root: PathBuf::from(crate::core::imaginator::DEFAULT_LAB_ROOT),
            node_id: "lab_node".to_string(),
            export_best: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImaginationResult {
    pub domain: String,
    pub goal: String,
    pub seed: u64,
    pub best_genome: ConceptGenome,
    pub report: EvaluationReport,
    pub raw_score: f32,
    pub novelty_score: f32,
    pub generations_completed: usize,
    pub mcts_expansions: usize,
    pub total_evaluations: usize,
    pub valid_candidates: usize,
    pub elapsed_ms: u64,
    pub discovered_macros: Vec<MacroNode>,
    pub exported_artifact: Option<PathBuf>,
    pub lab_shard_path: Option<PathBuf>,
}

#[derive(Debug, Clone)]
struct EvaluatedCandidate {
    genome: ConceptGenome,
    report: EvaluationReport,
    raw_score: f32,
    novelty_distance: f32,
    adjusted_fitness: f32,
    valid: bool,
    fingerprint: String,
}

struct MctsNode {
    genome: ConceptGenome,
    parent: Option<usize>,
    children: Vec<usize>,
    visits: u32,
    total_reward: f32,
    best_reward: f32,
}

/// Domain-agnostic hybrid MCTS + Parallel Evolutionary synthesis engine.
pub struct ImaginatorEngine {
    pub config: ImaginatorConfig,
}

impl ImaginatorEngine {
    pub fn new(config: ImaginatorConfig) -> Result<Self, ImaginationError> {
        assert_strict_lab_path(&config.lab_root)?;
        Ok(Self { config })
    }

    /// Executes Phase 1 (MCTS UCB1) + Phase 2 (Parallel Evolution with `rayon`) over any `DomainAdapter`.
    pub fn imagine<A: DomainAdapter>(
        &self,
        adapter: &A,
        graph: &CausalGraph,
        goal: &str,
    ) -> Result<ImaginationResult, ImaginationError> {
        assert_strict_lab_path(&self.config.lab_root)?;
        let started = Instant::now();
        let constraints = adapter.constraints();
        let macros_path = self.config.lab_root.join("macros.jsonl");
        let outputs_dir = self.config.lab_root.join("outputs");
        let lab_shards_dir = self.config.lab_root.join("shards");
        assert_strict_lab_path(&macros_path)?;
        assert_strict_lab_path(&outputs_dir)?;
        assert_strict_lab_path(&lab_shards_dir)?;
        if self.config.node_id.trim().is_empty() || self.config.node_id.contains(['/', '\\', ':']) {
            return Err(ImaginationError::InvalidConfig(
                "identificador de nodo inválido".into(),
            ));
        }
        let shard_file = lab_shards_dir.join(format!("{}.jsonl", self.config.node_id));
        let (mut lab_graph, previous_shard) = read_lab_shard(&shard_file)?;

        // Optionally load previously saved macros strictly sorted by `macro_id` for determinism;
        // when `use_saved_macros == false`, prior disk macros NEVER alter reproducibility.
        let mut active_macros: Vec<MacroNode> = if self.config.use_saved_macros {
            let mut loaded: Vec<MacroNode> = try_load_macros_jsonl(&macros_path)?
                .into_iter()
                .filter(|m| m.domain == adapter.domain_name())
                .collect();
            loaded.sort_by(|a, b| a.macro_id.cmp(&b.macro_id));
            loaded
        } else {
            Vec::new()
        };

        // Build bounded Rayon thread pool so parallel evaluation never freezes the PC
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(self.config.max_threads.max(1))
            .build()
            .map_err(|e| {
                ImaginationError::SearchFailed(format!("Error creando thread pool Rayon: {e}"))
            })?;

        let seeds = adapter.seed_from_graph(graph, goal);
        if seeds.is_empty() {
            return Err(ImaginationError::InvalidConfig(format!(
                "El adaptador '{}' no produjo semillas iniciales para '{}'",
                adapter.domain_name(),
                goal
            )));
        }

        let seed_fingerprints: BTreeSet<String> =
            seeds.iter().map(|s| s.structural_fingerprint()).collect();

        // =====================================================================
        // PHASE 1: MCTS Exploration with UCB1
        // =====================================================================
        let mut tree: Vec<MctsNode> = Vec::new();
        let mut mcts_archive: Vec<EvaluatedCandidate> = Vec::new();
        let mut total_evaluations = 0usize;
        let mut valid_candidates = 0usize;

        let seed_evals =
            evaluate_batch_parallel(&pool, adapter, &seeds, goal, &seeds, &seed_fingerprints);
        total_evaluations += seed_evals.len();
        for ev in seed_evals {
            if ev.valid {
                valid_candidates += 1;
            }
            tree.push(MctsNode {
                genome: ev.genome.clone(),
                parent: None,
                children: Vec::new(),
                visits: 1,
                total_reward: ev.adjusted_fitness,
                best_reward: ev.adjusted_fitness,
            });
            mcts_archive.push(ev);
        }

        let mut mcts_expansions = 0usize;
        let ucb_c = 1.15f32;
        for iter_idx in 0..self.config.mcts_iterations {
            if let Some(limit_ms) = self.config.budget_ms {
                if started.elapsed().as_millis() as u64 >= limit_ms / 2 && mcts_expansions >= 4 {
                    break;
                }
            }
            // Select node maximizing UCB1 deterministically
            let selected_idx = select_ucb1_node(&tree, ucb_c);

            // Expand 2 deterministic child mutations with per-individual derived RNG `(seed, phase=1, iter, child_idx)`
            let mut children_genomes = Vec::with_capacity(2);
            for child_idx in 0..2 {
                let mut child_rng = derive_individual_rng(self.config.seed, 1, iter_idx, child_idx);
                let mut child = tree[selected_idx].genome.clone();
                child.parent_ids = vec![tree[selected_idx].genome.id.clone()];
                child.generation = tree[selected_idx].genome.generation + 1;
                child.mutate(&constraints, &active_macros, &mut child_rng);
                children_genomes.push(child);
            }

            let evals = evaluate_batch_parallel(
                &pool,
                adapter,
                &children_genomes,
                goal,
                &seeds,
                &seed_fingerprints,
            );
            total_evaluations += evals.len();
            for ev in evals {
                mcts_expansions += 1;
                if ev.valid {
                    valid_candidates += 1;
                }
                let reward = ev.adjusted_fitness;
                let new_idx = tree.len();
                tree.push(MctsNode {
                    genome: ev.genome.clone(),
                    parent: Some(selected_idx),
                    children: Vec::new(),
                    visits: 1,
                    total_reward: reward,
                    best_reward: reward,
                });
                tree[selected_idx].children.push(new_idx);
                backpropagate_mcts(&mut tree, selected_idx, reward);
                mcts_archive.push(ev);
            }
        }

        // =====================================================================
        // PHASE 2: Parallel Evolution (Rayon) with Elitism, Tournament & Novelty
        // =====================================================================
        let pop_size = self.config.population_size.max(6);
        let mut population = build_initial_population(
            &mcts_archive,
            &seeds,
            &constraints,
            &active_macros,
            pop_size,
            self.config.seed,
        );

        let mut elite_pool: BTreeMap<String, (ConceptGenome, f32)> = BTreeMap::new();
        let mut global_best: Option<EvaluatedCandidate> = None;
        let mut generations_completed = 0usize;

        for gen_idx in 0..self.config.generations.max(1) {
            if let Some(limit_ms) = self.config.budget_ms {
                if gen_idx > 0 && started.elapsed().as_millis() as u64 >= limit_ms {
                    break;
                }
            }

            let mut evaluated = evaluate_batch_parallel(
                &pool,
                adapter,
                &population,
                goal,
                &seeds,
                &seed_fingerprints,
            );
            total_evaluations += evaluated.len();
            valid_candidates += evaluated.iter().filter(|e| e.valid).count();

            // Penalize duplicate fingerprints inside the same generation to keep diversity high
            apply_population_duplicate_penalty(&mut evaluated);

            // Deterministic rank: adjusted_fitness DESC, raw_score DESC, genome_id ASC, fingerprint ASC
            evaluated.sort_by(compare_candidates_deterministic);

            for cand in &evaluated {
                if cand.valid && cand.raw_score >= MACRO_PROMOTION_MIN_FITNESS {
                    elite_pool
                        .entry(cand.fingerprint.clone())
                        .and_modify(|(_, best_s)| {
                            if cand.raw_score > *best_s {
                                *best_s = cand.raw_score;
                            }
                        })
                        .or_insert_with(|| (cand.genome.clone(), cand.raw_score));
                }
            }

            if let Some(top) = evaluated.first() {
                let should_replace = match &global_best {
                    None => true,
                    Some(prev) => compare_candidates_deterministic(top, prev).is_lt(),
                };
                if should_replace {
                    global_best = Some(top.clone());
                }
            }

            generations_completed += 1;

            // Mid-run hierarchical macro discovery (sorted deterministically by macro_id)
            if generations_completed.is_multiple_of(4) && elite_pool.len() >= 2 {
                let elite_vec: Vec<(ConceptGenome, f32)> = elite_pool.values().cloned().collect();
                let new_macros = extract_recurring_macros(adapter.domain_name(), &elite_vec);
                for m in new_macros {
                    if !active_macros.iter().any(|old| old.macro_id == m.macro_id) {
                        active_macros.push(m);
                    }
                }
                active_macros.sort_by(|a, b| a.macro_id.cmp(&b.macro_id));
            }

            // Produce next generation deterministically using per-individual `(seed, phase=3, gen, idx)` RNG
            if gen_idx + 1 < self.config.generations.max(1) {
                population = breed_next_generation(
                    &evaluated,
                    pop_size,
                    &constraints,
                    &active_macros,
                    self.config.seed,
                    gen_idx,
                );
            }
        }

        // Final macro extraction & persistence strictly in `knowledge_lab/macros.jsonl`.
        // Core.3.6.3-lab: NEVER swallow persistence errors; propagate `PersistFailed` / `LabIsolationViolation`.
        let elite_vec: Vec<(ConceptGenome, f32)> = elite_pool.values().cloned().collect();
        let discovered_macros = extract_recurring_macros(adapter.domain_name(), &elite_vec);
        if !discovered_macros.is_empty() {
            if let Err(err) = save_macros_jsonl_atomic(&macros_path, &discovered_macros) {
                log_lab_error(
                    &self.config.lab_root,
                    &format!("Error persistiendo macros de laboratorio: {err}"),
                );
                return Err(err);
            }
        }

        let best = global_best.ok_or_else(|| {
            ImaginationError::SearchFailed("Ningun candidato fue evaluado".to_string())
        })?;

        // Export best artifact ONLY if it actually passed `decode` + `validate_rules` (`score > 0.0`).
        // Core.3.6.3-lab: NEVER swallow export or shard persistence errors; propagate `ExportFailed` /
        // `PersistFailed` / `LabIsolationViolation` unconditionally!
        let mut exported_artifact = None;
        let mut lab_shard_path = None;
        if best.valid && best.raw_score > 0.0 {
            if self.config.export_best {
                assert_strict_lab_path(&outputs_dir)?;
                fs::create_dir_all(&outputs_dir).map_err(|e| {
                    let err = ImaginationError::ExportFailed {
                        path: outputs_dir.clone(),
                        reason: format!("no se pudo crear directorio de salida lab: {e}"),
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    err
                })?;
                assert_strict_lab_path(&outputs_dir)?;

                let art = adapter.decode(&best.genome).map_err(|e| {
                    let err = ImaginationError::ExportFailed {
                        path: outputs_dir.clone(),
                        reason: format!("fallo decode antes de exportar: {e}"),
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    err
                })?;
                adapter.validate_rules(&art).map_err(|v| {
                    let err = ImaginationError::ExportFailed {
                        path: outputs_dir.clone(),
                        reason: format!(
                            "candidato incumplio validate_rules antes de exportar: {v}"
                        ),
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    err
                })?;

                let path = adapter.export_artifact(&art, &outputs_dir).map_err(|e| {
                    let msg = e.to_string();
                    let err = if msg.contains("LabIsolationViolation") {
                        ImaginationError::LabIsolationViolation {
                            target: outputs_dir.clone(),
                            resolved: None,
                            reason: msg,
                        }
                    } else {
                        ImaginationError::ExportFailed {
                            path: outputs_dir.clone(),
                            reason: msg,
                        }
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    err
                })?;

                // Strict post-export verification: path must stay isolated, exist as a file, and be > 0 bytes
                assert_strict_lab_path(&path)?;
                let meta = fs::metadata(&path).map_err(|e| {
                    let err = ImaginationError::ExportFailed {
                        path: path.clone(),
                        reason: format!("archivo exportado no verificable en disco: {e}"),
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    err
                })?;
                if !meta.is_file() || meta.len() == 0 {
                    let err = ImaginationError::ExportFailed {
                        path: path.clone(),
                        reason: format!(
                            "archivo exportado invalido (is_file={}, bytes={})",
                            meta.is_file(),
                            meta.len()
                        ),
                    };
                    log_lab_error(&self.config.lab_root, &err.to_string());
                    return Err(err);
                }
                exported_artifact = Some(path);
            }

            // Replace only the complete, verified snapshot read at the start of this search.
            let cid = lab_graph.upsert_concept(ConceptNode::new_hypothesis(
                format!("imaginator::{}", adapter.domain_name()),
                goal,
                format!("seed={}", self.config.seed),
                best.genome
                    .nodes
                    .iter()
                    .take(8)
                    .map(|n| n.op_type.clone())
                    .collect(),
                best.report.summary.clone(),
                exported_artifact
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| format!("lab://{}", best.genome.id)),
                &self.config.node_id,
            ));
            lab_graph
                .record_practice_outcome(
                    &cid,
                    true,
                    format!(
                        "score={:.3} novelty={:.2} gens={}",
                        best.raw_score, best.novelty_distance, generations_completed
                    ),
                    None,
                )
                .map_err(ImaginationError::SearchFailed)?;
            let shard_payload = lab_graph.to_jsonl(None);
            if validate_jsonl_strict(&shard_payload) != Ok(lab_graph.len()) {
                return Err(persistence_error(
                    &shard_file,
                    "serialización incompleta o inválida del shard",
                ));
            }
            let saved = replace_lab_snapshot(
                &shard_file,
                shard_payload.as_bytes(),
                previous_shard.as_deref().map(str::as_bytes),
            )
            .inspect_err(|err| {
                log_lab_error(&self.config.lab_root, &err.to_string());
            })?;
            lab_shard_path = Some(saved);
        }

        let elapsed_ms = started.elapsed().as_millis() as u64;
        logger::log_info(
            "imaginator",
            &format!(
                "Completado domain='{}' goal='{}' seed={} | raw_score={:.3} novelty={:.2} gens={} evals={} valid={} macros={} ({elapsed_ms} ms)",
                adapter.domain_name(),
                goal,
                self.config.seed,
                best.raw_score,
                best.novelty_distance,
                generations_completed,
                total_evaluations,
                valid_candidates,
                discovered_macros.len()
            ),
        );

        Ok(ImaginationResult {
            domain: adapter.domain_name().to_string(),
            goal: goal.to_string(),
            seed: self.config.seed,
            best_genome: best.genome,
            report: best.report,
            raw_score: best.raw_score,
            novelty_score: best.novelty_distance,
            generations_completed,
            mcts_expansions,
            total_evaluations,
            valid_candidates,
            elapsed_ms,
            discovered_macros,
            exported_artifact,
            lab_shard_path,
        })
    }
}

/// Read-only preflight. The production loader can quarantine and salvage invalid
/// rows. Lab updates must instead abort before writing any output or rotating backups.
fn read_lab_shard(path: &Path) -> Result<(CausalGraph, Option<String>), ImaginationError> {
    let snapshot = read_lab_jsonl(path)?;
    let mut graph = CausalGraph::new();
    if let Some(raw) = &snapshot {
        let count = validate_jsonl_strict(raw).map_err(|errors| {
            let reason = errors.first().map_or_else(
                || "shard corrupto".to_string(),
                |(line, reason)| format!("shard corrupto en línea {line}: {reason}"),
            );
            persistence_error(path, reason)
        })?;
        let report = graph.merge_jsonl_str(raw);
        if count == 0 || report.malformed_lines != 0 || graph.len() != count {
            return Err(persistence_error(
                path,
                "shard vacío o con registros duplicados o inválidos",
            ));
        }
    }
    Ok((graph, snapshot))
}

fn evaluate_batch_parallel<A: DomainAdapter>(
    pool: &rayon::ThreadPool,
    adapter: &A,
    genomes: &[ConceptGenome],
    goal: &str,
    seeds: &[ConceptGenome],
    seed_fingerprints: &BTreeSet<String>,
) -> Vec<EvaluatedCandidate> {
    pool.install(|| {
        genomes
            .par_iter()
            .map(|g| evaluate_one_strict(adapter, g, goal, seeds, seed_fingerprints))
            .collect()
    })
}

/// Strict anti-cheat evaluation pipeline:
/// `decode()` -> `validate_rules()` (any error => strictly `0.0`) -> `evaluate()` -> novelty check.
fn evaluate_one_strict<A: DomainAdapter>(
    adapter: &A,
    genome: &ConceptGenome,
    goal: &str,
    seeds: &[ConceptGenome],
    seed_fingerprints: &BTreeSet<String>,
) -> EvaluatedCandidate {
    let fingerprint = genome.structural_fingerprint();

    let artifact = match adapter.decode(genome) {
        Ok(a) => a,
        Err(err) => {
            return EvaluatedCandidate {
                genome: genome.clone(),
                report: EvaluationReport::zero(err.to_string()),
                raw_score: 0.0,
                novelty_distance: 0.0,
                adjusted_fitness: 0.0,
                valid: false,
                fingerprint,
            };
        }
    };

    if let Err(violation) = adapter.validate_rules(&artifact) {
        return EvaluatedCandidate {
            genome: genome.clone(),
            report: EvaluationReport::zero(violation.to_string()),
            raw_score: 0.0,
            novelty_distance: 0.0,
            adjusted_fitness: 0.0,
            valid: false,
            fingerprint,
        };
    }

    let report = adapter.evaluate(&artifact, goal);
    let raw_score = if report.score.is_finite() {
        report.score.clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Measure structural novelty relative to initial seed genomes
    let min_seed_dist = seeds
        .iter()
        .map(|s| genome.structural_distance(s))
        .fold(1.0f32, f32::min);
    let is_exact_seed = seed_fingerprints.contains(&fingerprint);

    let adjusted_fitness = if raw_score <= 0.0 {
        0.0
    } else if is_exact_seed || min_seed_dist < 0.04 {
        // Penalize trivial copy of initial seed so creative variation wins
        (raw_score * 0.70).clamp(0.0, 1.0)
    } else if min_seed_dist >= 0.15 {
        // Reward verified structural novelty without distorting the real evaluation scale
        (raw_score + 0.03 * min_seed_dist).clamp(0.0, 1.0)
    } else {
        raw_score
    };

    EvaluatedCandidate {
        genome: genome.clone(),
        report,
        raw_score,
        novelty_distance: min_seed_dist,
        adjusted_fitness,
        valid: raw_score > 0.0,
        fingerprint,
    }
}

fn select_ucb1_node(tree: &[MctsNode], c: f32) -> usize {
    let total_visits: u32 = tree.iter().map(|n| n.visits).sum::<u32>().max(1);
    let ln_total = (total_visits as f32).ln().max(0.0);

    let mut best_idx = 0usize;
    let mut best_ucb = f32::NEG_INFINITY;
    for (idx, node) in tree.iter().enumerate() {
        let visits = node.visits.max(1) as f32;
        let mean = node.total_reward / visits;
        let explore = c * (ln_total / visits).sqrt();
        let ucb = mean * 0.6 + node.best_reward * 0.4 + explore;
        if ucb > best_ucb {
            best_ucb = ucb;
            best_idx = idx;
        }
    }
    best_idx
}

fn backpropagate_mcts(tree: &mut [MctsNode], start_idx: usize, reward: f32) {
    let mut cursor = Some(start_idx);
    while let Some(idx) = cursor {
        tree[idx].visits = tree[idx].visits.saturating_add(1);
        tree[idx].total_reward += reward;
        if reward > tree[idx].best_reward {
            tree[idx].best_reward = reward;
        }
        cursor = tree[idx].parent;
    }
}

/// Derives an independent, 100% deterministic `ChaCha8Rng` for `(seed, phase, generation, index)`
/// via SplitMix64 mixing so parallel thread scheduling never alters any mutation or selection.
fn derive_individual_rng(
    base_seed: u64,
    phase: u64,
    generation: usize,
    index: usize,
) -> ChaCha8Rng {
    let mut z = base_seed
        .wrapping_add(phase.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add((generation as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add((index as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ChaCha8Rng::seed_from_u64(z)
}

fn build_initial_population(
    mcts_archive: &[EvaluatedCandidate],
    seeds: &[ConceptGenome],
    constraints: &GenomeConstraints,
    macros: &[MacroNode],
    pop_size: usize,
    base_seed: u64,
) -> Vec<ConceptGenome> {
    let mut sorted = mcts_archive.to_vec();
    sorted.sort_by(compare_candidates_deterministic);

    let mut pop = Vec::with_capacity(pop_size);
    let mut seen_fp = BTreeSet::new();

    for cand in &sorted {
        if pop.len() >= pop_size / 2 {
            break;
        }
        if seen_fp.insert(cand.fingerprint.clone()) {
            pop.push(cand.genome.clone());
        }
    }

    let base_len = pop.len();
    while pop.len() < pop_size {
        let slot = pop.len();
        let mut ind_rng = derive_individual_rng(base_seed, 2, 0, slot);
        let base = if base_len > 0 && ind_rng.gen_bool(0.6) {
            pop[ind_rng.gen_range(0..base_len)].clone()
        } else {
            seeds[ind_rng.gen_range(0..seeds.len())].clone()
        };
        let mut mutated = base;
        mutated.mutate(constraints, macros, &mut ind_rng);
        pop.push(mutated);
    }
    pop
}

fn apply_population_duplicate_penalty(evaluated: &mut [EvaluatedCandidate]) {
    let mut seen = BTreeSet::new();
    for cand in evaluated.iter_mut() {
        if !seen.insert(cand.fingerprint.clone()) {
            // Exact duplicates inside the same generation are heavily penalized
            cand.adjusted_fitness *= 0.45;
        }
    }
}

fn compare_candidates_deterministic(
    a: &EvaluatedCandidate,
    b: &EvaluatedCandidate,
) -> std::cmp::Ordering {
    b.adjusted_fitness
        .partial_cmp(&a.adjusted_fitness)
        .unwrap_or(std::cmp::Ordering::Equal)
        .then_with(|| {
            b.raw_score
                .partial_cmp(&a.raw_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .then_with(|| a.genome.id.cmp(&b.genome.id))
        .then_with(|| a.fingerprint.cmp(&b.fingerprint))
}

fn breed_next_generation(
    ranked: &[EvaluatedCandidate],
    pop_size: usize,
    constraints: &GenomeConstraints,
    macros: &[MacroNode],
    base_seed: u64,
    gen_idx: usize,
) -> Vec<ConceptGenome> {
    if ranked.is_empty() {
        return Vec::new();
    }
    let elite_count = (pop_size / 5).clamp(2, ranked.len());
    let mut next_pop = Vec::with_capacity(pop_size);

    // 1. Elitism: preserve top distinct elites unmodified
    for cand in ranked.iter().take(elite_count) {
        next_pop.push(cand.genome.clone());
    }

    // 2. Per-individual seeded tournament selection (k=3) + crossover + mutation
    for slot in elite_count..pop_size {
        let mut ind_rng = derive_individual_rng(base_seed, 3, gen_idx, slot);
        let p1 = tournament_pick(ranked, 3, &mut ind_rng);
        let p2 = tournament_pick(ranked, 3, &mut ind_rng);
        let mut child = if ind_rng.gen_bool(0.65) {
            ConceptGenome::crossover(&p1.genome, &p2.genome, constraints, &mut ind_rng)
        } else {
            let mut c = p1.genome.clone();
            c.generation += 1;
            c
        };
        if ind_rng.gen_bool(0.85) {
            child.mutate(constraints, macros, &mut ind_rng);
        }
        next_pop.push(child);
    }
    next_pop
}

fn tournament_pick<'a>(
    ranked: &'a [EvaluatedCandidate],
    k: usize,
    rng: &mut ChaCha8Rng,
) -> &'a EvaluatedCandidate {
    let mut best_idx = rng.gen_range(0..ranked.len());
    for _ in 1..k.min(ranked.len()) {
        let cand_idx = rng.gen_range(0..ranked.len());
        if cand_idx < best_idx {
            // `ranked` is already sorted best-first, so smaller index == strictly higher fitness
            best_idx = cand_idx;
        }
    }
    &ranked[best_idx]
}

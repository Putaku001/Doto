//! **Universal Graph Genome & Hierarchical Compression (`genome.rs`)**
//!
//! Represents candidate creative solutions as deterministic Directed Acyclic Graphs (DAGs)
//! built from typed `GeneNode`s grounded in verified `CausalGraph` concepts:
//! - Pure, reproducible genetic operators (`mutate`, `crossover`) driven strictly by `ChaCha8Rng`.
//! - Canonical topological hashing for novelty checks and duplicate rejection.
//! - Hierarchical compression (`MacroNode`) persisted strictly in `knowledge_lab/macros.jsonl`
//!   whenever a recurring subgraph appears in multiple valid solutions with `fitness >= 0.75`.

use super::{assert_strict_lab_path, persistence_error, replace_lab_snapshot, ImaginationError};
use chrono::Utc;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Minimum fitness required before a recurring subgraph may be promoted to a reusable `MacroNode`.
pub const MACRO_PROMOTION_MIN_FITNESS: f32 = 0.75;
/// Minimum number of distinct high-fitness solutions in which a subgraph must recur to become a macro.
pub const MACRO_PROMOTION_MIN_OCCURRENCES: usize = 2;

/// Universal operation family inside a `ConceptGenome` DAG.
/// Domain adapters interpret the symbolic `op_type` and bounded numeric/symbolic parameters.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GeneNode {
    pub id: u32,
    /// Domain-interpreted operation tag (e.g. `"sdf_sphere"`, `"sdf_smin"`, `"ast_mul"`, `"macro_ref"`).
    pub op_type: String,
    /// Bounded numeric parameters (e.g. position/radius/weight/constant).
    pub params: Vec<f32>,
    /// Optional symbolic tags (e.g. axis `"x"`, macro id `"mac_..."`, variable `"t"`).
    #[serde(default)]
    pub symbols: Vec<String>,
    /// Upstream parent/child input node IDs forming a strict DAG (every input ID < self.id in topological order).
    #[serde(default)]
    pub inputs: Vec<u32>,
    /// Optional verified `CausalGraph` concept IDs that seeded this gene.
    #[serde(default)]
    pub causal_sources: Vec<String>,
    /// Authorship attribution (`DOTO_NODE_ID`).
    pub origin_node: String,
}

impl GeneNode {
    pub fn canonical_signature(&self) -> String {
        let mut s = format!("{}:[", self.op_type);
        for (i, p) in self.params.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            // Quantize to 2 decimals for structural/macro equivalence
            let q = (p * 100.0).round() as i64;
            s.push_str(&q.to_string());
        }
        s.push_str("]:[");
        for (i, sym) in self.symbols.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(sym);
        }
        s.push_str("]:in=");
        s.push_str(&self.inputs.len().to_string());
        s
    }
}

/// Domain-configurable mutation vocabulary so `ConceptGenome::mutate` stays 100% domain-agnostic
/// while always producing structurally legal parameter ranges and arities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpSpec {
    pub op_type: String,
    pub min_inputs: usize,
    pub max_inputs: usize,
    pub param_bounds: Vec<(f32, f32)>,
    pub symbol_choices: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenomeConstraints {
    pub domain: String,
    pub min_nodes: usize,
    pub max_nodes: usize,
    pub max_depth: usize,
    pub ops: Vec<OpSpec>,
}

impl GenomeConstraints {
    pub fn find_op(&self, op_type: &str) -> Option<&OpSpec> {
        self.ops.iter().find(|o| o.op_type == op_type)
    }

    pub fn leaf_ops(&self) -> Vec<&OpSpec> {
        self.ops.iter().filter(|o| o.min_inputs == 0).collect()
    }

    pub fn composite_ops(&self) -> Vec<&OpSpec> {
        self.ops.iter().filter(|o| o.min_inputs > 0).collect()
    }
}

/// Directed Acyclic Graph (DAG) representing a creative candidate in any domain.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptGenome {
    pub id: String,
    pub domain: String,
    pub nodes: Vec<GeneNode>,
    pub root_id: u32,
    pub origin_node: String,
    #[serde(default)]
    pub parent_ids: Vec<String>,
    pub generation: usize,
}

impl ConceptGenome {
    pub fn new(
        domain: impl Into<String>,
        nodes: Vec<GeneNode>,
        root_id: u32,
        origin_node: impl Into<String>,
    ) -> Self {
        let mut g = Self {
            id: String::new(),
            domain: domain.into(),
            nodes,
            root_id,
            origin_node: origin_node.into(),
            parent_ids: Vec::new(),
            generation: 0,
        };
        g.refresh_id();
        g
    }

    pub fn node_by_id(&self, id: u32) -> Option<&GeneNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    pub fn next_node_id(&self) -> u32 {
        self.nodes.iter().map(|n| n.id).max().unwrap_or(0) + 1
    }

    /// Recomputes a deterministic structural SHA-256 prefix ID for deduplication and novelty scoring.
    pub fn refresh_id(&mut self) {
        let fp = self.structural_fingerprint();
        self.id = format!("gen_{}", &fp[..16.min(fp.len())]);
    }

    /// Deterministic structural fingerprint of the reachable DAG rooted at `root_id`.
    pub fn structural_fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.domain.as_bytes());
        hasher.update(b"|");
        let repr = self.subtree_canonical_repr(self.root_id, 0, &mut BTreeSet::new());
        hasher.update(repr.as_bytes());
        let digest = hasher.finalize();
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Returns canonical representation of the subgraph rooted at `node_id` (cycle-safe).
    pub fn subtree_canonical_repr(
        &self,
        node_id: u32,
        depth: usize,
        visiting: &mut BTreeSet<u32>,
    ) -> String {
        if depth > 32 || !visiting.insert(node_id) {
            return "CYCLE".to_string();
        }
        let Some(node) = self.node_by_id(node_id) else {
            visiting.remove(&node_id);
            return "MISSING".to_string();
        };
        let mut out = node.canonical_signature();
        if !node.inputs.is_empty() {
            out.push('(');
            for (idx, &inp) in node.inputs.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                out.push_str(&self.subtree_canonical_repr(inp, depth + 1, visiting));
            }
            out.push(')');
        }
        visiting.remove(&node_id);
        out
    }

    /// Checks strict DAG acyclicity, valid input references, and bounded depth.
    pub fn is_valid_dag(&self, max_depth: usize) -> bool {
        if self.nodes.is_empty() || self.node_by_id(self.root_id).is_none() {
            return false;
        }
        let mut visiting = BTreeSet::new();
        let mut memo = BTreeMap::new();
        match self.compute_depth(self.root_id, &mut visiting, &mut memo) {
            Some(d) => d <= max_depth,
            None => false,
        }
    }

    pub fn depth(&self) -> usize {
        let mut visiting = BTreeSet::new();
        let mut memo = BTreeMap::new();
        self.compute_depth(self.root_id, &mut visiting, &mut memo)
            .unwrap_or(usize::MAX)
    }

    fn compute_depth(
        &self,
        node_id: u32,
        visiting: &mut BTreeSet<u32>,
        memo: &mut BTreeMap<u32, usize>,
    ) -> Option<usize> {
        if let Some(&d) = memo.get(&node_id) {
            return Some(d);
        }
        if !visiting.insert(node_id) {
            return None; // Cycle detected!
        }
        let node = self.node_by_id(node_id)?;
        let mut max_child = 0usize;
        for &inp in &node.inputs {
            let cd = self.compute_depth(inp, visiting, memo)?;
            max_child = max_child.max(cd);
        }
        visiting.remove(&node_id);
        let d = 1 + max_child;
        memo.insert(node_id, d);
        Some(d)
    }

    /// Returns the set of node IDs reachable from `root_id`.
    pub fn reachable_ids(&self) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        let mut stack = vec![self.root_id];
        while let Some(id) = stack.pop() {
            if out.insert(id) {
                if let Some(n) = self.node_by_id(id) {
                    for &inp in &n.inputs {
                        stack.push(inp);
                    }
                }
            }
        }
        out
    }

    /// Removes unreachable dead nodes to keep genomes compact and deterministic.
    pub fn prune_unreachable(&mut self) {
        let reach = self.reachable_ids();
        self.nodes.retain(|n| reach.contains(&n.id));
    }

    /// Structural novelty distance in `[0.0, 1.0]` relative to another genome (`0.0` = identical).
    pub fn structural_distance(&self, other: &ConceptGenome) -> f32 {
        if self.structural_fingerprint() == other.structural_fingerprint() {
            return 0.0;
        }
        let set_a: BTreeSet<String> = self.nodes.iter().map(|n| n.canonical_signature()).collect();
        let set_b: BTreeSet<String> = other
            .nodes
            .iter()
            .map(|n| n.canonical_signature())
            .collect();
        let union = set_a.union(&set_b).count();
        if union == 0 {
            return 0.0;
        }
        let inter = set_a.intersection(&set_b).count();
        (1.0 - (inter as f32 / union as f32)).clamp(0.0, 1.0)
    }

    /// Pure deterministic mutation operator: perturbs parameters, swaps an op, inserts a new
    /// valid composite/leaf node, or prunes a redundant node while preserving DAG validity.
    pub fn mutate(
        &mut self,
        constraints: &GenomeConstraints,
        macros: &[MacroNode],
        rng: &mut ChaCha8Rng,
    ) {
        if constraints.ops.is_empty() || self.nodes.is_empty() {
            return;
        }

        let backup = self.clone();
        let roll: u8 = rng.gen_range(0..100);

        if roll < 45 {
            // 1. Parameter perturbation (bounded Gaussian-like delta)
            self.mutate_params(constraints, rng);
        } else if roll < 70 && self.nodes.len() + 2 <= constraints.max_nodes {
            // 2. Insert a new leaf + composite op wrapping an existing node (or inject a MacroNode)
            if !macros.is_empty() && rng.gen_bool(0.30) {
                let m = &macros[rng.gen_range(0..macros.len())];
                self.inject_macro(m, constraints, rng);
            } else {
                self.insert_composed_node(constraints, rng);
            }
        } else if roll < 88 {
            // 3. Swap operation type of a compatible node (same arity)
            self.swap_node_op(constraints, rng);
        } else if self.nodes.len() > constraints.min_nodes {
            // 4. Delete/bypass an intermediate node safely
            self.bypass_random_node(rng);
        } else {
            self.mutate_params(constraints, rng);
        }

        self.prune_unreachable();
        if !self.is_valid_dag(constraints.max_depth)
            || self.nodes.len() < constraints.min_nodes
            || self.nodes.len() > constraints.max_nodes
        {
            *self = backup;
            self.mutate_params(constraints, rng);
        }
        self.refresh_id();
    }

    fn mutate_params(&mut self, constraints: &GenomeConstraints, rng: &mut ChaCha8Rng) {
        let idx = rng.gen_range(0..self.nodes.len());
        let node = &mut self.nodes[idx];
        if let Some(spec) = constraints.find_op(&node.op_type) {
            if !spec.param_bounds.is_empty() {
                // Perturb 1 or 2 parameters within strict bounds
                let count = if spec.param_bounds.len() > 1 && rng.gen_bool(0.45) {
                    2
                } else {
                    1
                };
                for _ in 0..count {
                    let p_idx = rng.gen_range(0..spec.param_bounds.len());
                    let (lo, hi) = spec.param_bounds[p_idx];
                    while node.params.len() <= p_idx {
                        node.params.push((lo + hi) * 0.5);
                    }
                    let span = (hi - lo).abs();
                    let delta: f32 = rng.gen_range(-0.22..=0.22) * span;
                    let next = if rng.gen_bool(0.15) {
                        rng.gen_range(lo..=hi)
                    } else {
                        (node.params[p_idx] + delta).clamp(lo, hi)
                    };
                    if next.is_finite() {
                        node.params[p_idx] = next;
                    }
                }
            }
            if !spec.symbol_choices.is_empty() && rng.gen_bool(0.35) {
                let choice =
                    spec.symbol_choices[rng.gen_range(0..spec.symbol_choices.len())].clone();
                if node.symbols.is_empty() {
                    node.symbols.push(choice);
                } else {
                    node.symbols[0] = choice;
                }
            }
        }
    }

    fn insert_composed_node(&mut self, constraints: &GenomeConstraints, rng: &mut ChaCha8Rng) {
        let composites = constraints.composite_ops();
        let leaves = constraints.leaf_ops();
        if composites.is_empty() || leaves.is_empty() {
            return;
        }
        let comp_spec = composites[rng.gen_range(0..composites.len())];
        let arity = if comp_spec.min_inputs == comp_spec.max_inputs {
            comp_spec.min_inputs
        } else {
            rng.gen_range(comp_spec.min_inputs..=comp_spec.max_inputs)
        };

        let target_idx = rng.gen_range(0..self.nodes.len());
        let target_id = self.nodes[target_idx].id;

        let mut inputs = vec![target_id];
        while inputs.len() < arity {
            if rng.gen_bool(0.75) && self.nodes.len() + 2 <= constraints.max_nodes {
                let leaf_spec = leaves[rng.gen_range(0..leaves.len())];
                let leaf_id = self.next_node_id();
                let leaf =
                    spawn_random_gene(leaf_id, leaf_spec, Vec::new(), &self.origin_node, rng);
                self.nodes.push(leaf);
                inputs.push(leaf_id);
            } else {
                let existing_id = self.nodes[rng.gen_range(0..self.nodes.len())].id;
                inputs.push(existing_id);
            }
        }

        let new_id = self.next_node_id();
        let comp_node = spawn_random_gene(new_id, comp_spec, inputs, &self.origin_node, rng);
        self.nodes.push(comp_node);

        if target_id == self.root_id {
            self.root_id = new_id;
        } else {
            // Rewire one parent reference from target_id -> new_id
            for n in &mut self.nodes {
                if n.id == new_id {
                    continue;
                }
                for inp in &mut n.inputs {
                    if *inp == target_id {
                        *inp = new_id;
                        return;
                    }
                }
            }
            self.root_id = new_id;
        }
    }

    fn inject_macro(
        &mut self,
        mac: &MacroNode,
        constraints: &GenomeConstraints,
        rng: &mut ChaCha8Rng,
    ) {
        if mac.nodes.is_empty() || self.nodes.len() + mac.nodes.len() + 1 > constraints.max_nodes {
            return;
        }
        let composites: Vec<&OpSpec> = constraints
            .ops
            .iter()
            .filter(|o| o.min_inputs <= 2 && o.max_inputs >= 2)
            .collect();
        if composites.is_empty() {
            return;
        }

        let mut id_map = BTreeMap::new();
        for (next_id, mn) in (self.next_node_id()..).zip(mac.nodes.iter()) {
            id_map.insert(mn.id, next_id);
        }
        for mn in &mac.nodes {
            let mut cloned = mn.clone();
            cloned.id = id_map[&mn.id];
            cloned.inputs = mn
                .inputs
                .iter()
                .filter_map(|old| id_map.get(old).copied())
                .collect();
            self.nodes.push(cloned);
        }
        let Some(&macro_root_new) = id_map.get(&mac.root_id) else {
            return;
        };

        let join_spec = composites[rng.gen_range(0..composites.len())];
        let join_id = self.next_node_id();
        let join_node = spawn_random_gene(
            join_id,
            join_spec,
            vec![self.root_id, macro_root_new],
            &self.origin_node,
            rng,
        );
        self.nodes.push(join_node);
        self.root_id = join_id;
    }

    fn swap_node_op(&mut self, constraints: &GenomeConstraints, rng: &mut ChaCha8Rng) {
        let idx = rng.gen_range(0..self.nodes.len());
        let arity = self.nodes[idx].inputs.len();
        let compatible: Vec<&OpSpec> = constraints
            .ops
            .iter()
            .filter(|o| o.min_inputs <= arity && arity <= o.max_inputs)
            .collect();
        if compatible.is_empty() {
            return;
        }
        let chosen = compatible[rng.gen_range(0..compatible.len())];
        let existing_id = self.nodes[idx].id;
        let existing_inputs = self.nodes[idx].inputs.clone();
        let existing_sources = self.nodes[idx].causal_sources.clone();
        let origin = self.nodes[idx].origin_node.clone();
        let mut replacement = spawn_random_gene(existing_id, chosen, existing_inputs, &origin, rng);
        replacement.causal_sources = existing_sources;
        self.nodes[idx] = replacement;
    }

    fn bypass_random_node(&mut self, rng: &mut ChaCha8Rng) {
        let candidates: Vec<(u32, u32)> = self
            .nodes
            .iter()
            .filter(|n| !n.inputs.is_empty())
            .map(|n| (n.id, n.inputs[0]))
            .collect();
        if candidates.is_empty() {
            return;
        }
        let (remove_id, child_id) = candidates[rng.gen_range(0..candidates.len())];
        if self.root_id == remove_id {
            self.root_id = child_id;
        } else {
            for n in &mut self.nodes {
                for inp in &mut n.inputs {
                    if *inp == remove_id {
                        *inp = child_id;
                    }
                }
            }
        }
    }

    /// Pure deterministic crossover combining valid subgraphs from two parent genomes.
    pub fn crossover(
        parent_a: &ConceptGenome,
        parent_b: &ConceptGenome,
        constraints: &GenomeConstraints,
        rng: &mut ChaCha8Rng,
    ) -> ConceptGenome {
        let mut child = parent_a.clone();
        child.parent_ids = vec![parent_a.id.clone(), parent_b.id.clone()];
        child.generation = parent_a.generation.max(parent_b.generation) + 1;

        if parent_a.nodes.is_empty() || parent_b.nodes.is_empty() {
            child.refresh_id();
            return child;
        }

        // Select donor subtree from parent_b
        let donor_root = parent_b.nodes[rng.gen_range(0..parent_b.nodes.len())].id;
        let donor_nodes = collect_subgraph_nodes(parent_b, donor_root);
        if donor_nodes.is_empty() {
            child.refresh_id();
            return child;
        }

        // Remap donor IDs to avoid collisions with child
        let mut id_map = BTreeMap::new();
        for (next_id, dn) in (child.next_node_id()..).zip(donor_nodes.iter()) {
            id_map.insert(dn.id, next_id);
        }
        let mut remapped = Vec::with_capacity(donor_nodes.len());
        for dn in &donor_nodes {
            let mut copy = dn.clone();
            copy.id = id_map[&dn.id];
            copy.inputs = dn
                .inputs
                .iter()
                .filter_map(|old| id_map.get(old).copied())
                .collect();
            remapped.push(copy);
        }
        let new_donor_root = id_map[&donor_root];

        // Pick a replacement slot in child (either a non-root node input or root wrap)
        let replaceable: Vec<u32> = child
            .nodes
            .iter()
            .filter(|n| n.id != child.root_id)
            .map(|n| n.id)
            .collect();

        child.nodes.extend(remapped);
        if let Some(&target_id) = if replaceable.is_empty() {
            None
        } else {
            Some(&replaceable[rng.gen_range(0..replaceable.len())])
        } {
            for n in &mut child.nodes {
                for inp in &mut n.inputs {
                    if *inp == target_id {
                        *inp = new_donor_root;
                    }
                }
            }
        } else {
            // Wrap both roots with a binary composite if available
            let binaries: Vec<&OpSpec> = constraints
                .ops
                .iter()
                .filter(|o| o.min_inputs <= 2 && o.max_inputs >= 2)
                .collect();
            if !binaries.is_empty() {
                let join_spec = binaries[rng.gen_range(0..binaries.len())];
                let join_id = child.next_node_id();
                let join_node = spawn_random_gene(
                    join_id,
                    join_spec,
                    vec![child.root_id, new_donor_root],
                    &child.origin_node,
                    rng,
                );
                child.nodes.push(join_node);
                child.root_id = join_id;
            }
        }

        child.prune_unreachable();
        if !child.is_valid_dag(constraints.max_depth)
            || child.nodes.len() < constraints.min_nodes
            || child.nodes.len() > constraints.max_nodes
        {
            let mut fallback = parent_a.clone();
            fallback.parent_ids = vec![parent_a.id.clone(), parent_b.id.clone()];
            fallback.generation = child.generation;
            fallback.refresh_id();
            return fallback;
        }
        child.refresh_id();
        child
    }
}

pub fn spawn_random_gene(
    id: u32,
    spec: &OpSpec,
    inputs: Vec<u32>,
    origin_node: &str,
    rng: &mut ChaCha8Rng,
) -> GeneNode {
    let params: Vec<f32> = spec
        .param_bounds
        .iter()
        .map(|&(lo, hi)| {
            if (hi - lo).abs() < 1e-6 {
                lo
            } else {
                rng.gen_range(lo..=hi)
            }
        })
        .collect();
    let symbols = if spec.symbol_choices.is_empty() {
        Vec::new()
    } else {
        vec![spec.symbol_choices[rng.gen_range(0..spec.symbol_choices.len())].clone()]
    };
    GeneNode {
        id,
        op_type: spec.op_type.clone(),
        params,
        symbols,
        inputs,
        causal_sources: Vec::new(),
        origin_node: origin_node.to_string(),
    }
}

pub fn collect_subgraph_nodes(genome: &ConceptGenome, root_id: u32) -> Vec<GeneNode> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root_id];
    let mut out = Vec::new();
    while let Some(id) = stack.pop() {
        if visited.insert(id) {
            if let Some(n) = genome.node_by_id(id) {
                for &inp in &n.inputs {
                    stack.push(inp);
                }
                out.push(n.clone());
            }
        }
    }
    out.sort_by_key(|n| n.id);
    out
}

/// Reusable compressed hierarchical block discovered from multiple high-fitness genomes.
/// Persisted strictly in `knowledge_lab/macros.jsonl` (NEVER touches production `knowledge/`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MacroNode {
    pub macro_id: String,
    pub domain: String,
    pub canonical_signature: String,
    pub nodes: Vec<GeneNode>,
    pub root_id: u32,
    pub avg_fitness: f32,
    pub occurrence_count: usize,
    pub created_at: String,
}

/// Discovers recurring non-trivial subgraphs (`>= 2` nodes) across elite solutions with
/// `fitness >= 0.75` and packages them into reusable `MacroNode` blocks.
pub fn extract_recurring_macros(domain: &str, elites: &[(ConceptGenome, f32)]) -> Vec<MacroNode> {
    let qualified: Vec<&(ConceptGenome, f32)> = elites
        .iter()
        .filter(|(_, fit)| *fit >= MACRO_PROMOTION_MIN_FITNESS)
        .collect();
    if qualified.len() < MACRO_PROMOTION_MIN_OCCURRENCES {
        return Vec::new();
    }

    // signature -> (example_nodes, root_id, distinct_genome_ids, fitness_sum)
    #[allow(clippy::type_complexity)]
    let mut freq: BTreeMap<String, (Vec<GeneNode>, u32, BTreeSet<String>, f32)> = BTreeMap::new();

    for (genome, fitness) in qualified {
        let mut seen_in_this_genome = BTreeSet::new();
        for node in &genome.nodes {
            if node.inputs.is_empty() {
                continue; // Only promote non-trivial composite subgraphs (>= 2 nodes)
            }
            let sub_nodes = collect_subgraph_nodes(genome, node.id);
            if sub_nodes.len() < 2 || sub_nodes.len() > 8 {
                continue;
            }
            let sig = genome.subtree_canonical_repr(node.id, 0, &mut BTreeSet::new());
            if !seen_in_this_genome.insert(sig.clone()) {
                continue;
            }
            let entry = freq
                .entry(sig)
                .or_insert_with(|| (sub_nodes, node.id, BTreeSet::new(), 0.0));
            if entry.2.insert(genome.id.clone()) {
                entry.3 += *fitness;
            }
        }
    }

    let mut macros = Vec::new();
    for (sig, (nodes, root_id, genome_ids, fit_sum)) in freq {
        let occ = genome_ids.len();
        if occ < MACRO_PROMOTION_MIN_OCCURRENCES {
            continue;
        }
        let avg_fitness = (fit_sum / occ as f32).clamp(0.0, 1.0);
        if avg_fitness < MACRO_PROMOTION_MIN_FITNESS {
            continue;
        }
        let mut hasher = Sha256::new();
        hasher.update(domain.as_bytes());
        hasher.update(b"|");
        hasher.update(sig.as_bytes());
        let d = hasher.finalize();
        let hex: String = d[..6].iter().map(|b| format!("{b:02x}")).collect();
        macros.push(MacroNode {
            macro_id: format!("mac_{hex}"),
            domain: domain.to_string(),
            canonical_signature: sig,
            nodes,
            root_id,
            avg_fitness,
            occurrence_count: occ,
            created_at: Utc::now().to_rfc3339(),
        });
    }
    macros.sort_by(|a, b| {
        b.avg_fitness
            .partial_cmp(&a.avg_fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.macro_id.cmp(&b.macro_id))
    });
    macros
}

/// Only a missing file represents a new lab database. Preserve the exact bytes for
/// the writer's comparison, including the original line endings.
pub(super) fn read_lab_jsonl(path: &Path) -> Result<Option<String>, ImaginationError> {
    assert_strict_lab_path(path)?;
    match fs::read_to_string(path) {
        Ok(raw) if !raw.trim().is_empty() => Ok(Some(raw)),
        Ok(_) => Err(persistence_error(
            path,
            "archivo JSONL existente vacío, se conserva el respaldo",
        )),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(persistence_error(
            path,
            format!("error leyendo JSONL previo: {e}"),
        )),
    }
}

fn parse_macros(path: &Path, raw: &str) -> Result<Vec<MacroNode>, ImaginationError> {
    let mut parsed = Vec::new();
    let mut ids = BTreeSet::new();
    for (index, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let invalid = |reason: &str| {
            persistence_error(
                path,
                format!("macro inválida en línea {}: {reason}", index + 1),
            )
        };
        let mac: MacroNode = serde_json::from_str(line).map_err(|e| invalid(&e.to_string()))?;
        if !mac.is_persistable() {
            return Err(invalid("datos o referencias de nodos inválidos"));
        }
        if !ids.insert(mac.macro_id.clone()) {
            return Err(invalid("identificador repetido"));
        }
        parsed.push(mac);
    }
    Ok(parsed)
}

impl MacroNode {
    // Serde JSON converts non-finite floats to null. Refuse them before publication.
    fn is_persistable(&self) -> bool {
        // Mutation can rewire a node to a new, higher id. Resolve references
        // against the entire set, independent of serialization order.
        let ids: BTreeSet<_> = self.nodes.iter().map(|node| node.id).collect();
        !self.macro_id.trim().is_empty()
            && !self.domain.trim().is_empty()
            && !self.canonical_signature.trim().is_empty()
            && (0.0..=1.0).contains(&self.avg_fitness)
            && ids.len() == self.nodes.len()
            && ids.contains(&self.root_id)
            && self.nodes.iter().all(|node| {
                !node.op_type.trim().is_empty()
                    && node.params.iter().all(|v| v.is_finite())
                    && node.inputs.iter().all(|id| ids.contains(id))
            })
    }
}

pub fn try_load_macros_jsonl(path: &Path) -> Result<Vec<MacroNode>, ImaginationError> {
    match read_lab_jsonl(path)? {
        Some(raw) => parse_macros(path, &raw),
        None => Ok(Vec::new()),
    }
}

/// Legacy read-only API. Search and all updates use the fallible loader instead.
pub fn load_macros_jsonl(path: &Path) -> Vec<MacroNode> {
    try_load_macros_jsonl(path).unwrap_or_else(|err| {
        crate::core::logger::log_error("imaginator", &err.to_string());
        Vec::new()
    })
}

pub fn save_macros_jsonl_atomic(
    path: &Path,
    incoming: &[MacroNode],
) -> Result<usize, ImaginationError> {
    let previous = read_lab_jsonl(path)?;
    let mut merged: BTreeMap<String, MacroNode> =
        parse_macros(path, previous.as_deref().unwrap_or(""))?
            .into_iter()
            .map(|m| (m.macro_id.clone(), m))
            .collect();
    for mac in incoming {
        if !mac.is_persistable() {
            return Err(persistence_error(path, "macro entrante inválida"));
        }
        merged
            .entry(mac.macro_id.clone())
            .and_modify(|prev| {
                prev.occurrence_count = prev.occurrence_count.max(mac.occurrence_count);
                prev.avg_fitness = prev.avg_fitness.max(mac.avg_fitness);
            })
            .or_insert_with(|| mac.clone());
    }
    let mut payload = Vec::new();
    for m in merged.values() {
        serde_json::to_writer(&mut payload, m)
            .map_err(|e| persistence_error(path, format!("no se pudo serializar la macro: {e}")))?;
        payload.push(b'\n');
    }
    replace_lab_snapshot(path, &payload, previous.as_deref().map(str::as_bytes))?;
    Ok(merged.len())
}

#[cfg(test)]
mod persistence_tests {
    use super::*;
    use crate::core::imaginator::{AstLogicAdapter, ImaginatorConfig, ImaginatorEngine};
    use crate::core::mind::{CausalGraph, ConceptNode};
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn workspace(label: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "knowledge_lab_{label}_{}_{nonce}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn corrupt_shard_preserves_primary_and_good_backup_without_salvage_or_quarantine() {
        let dir = workspace("shard");
        let shards = dir.join("shards");
        fs::create_dir(&shards).unwrap();
        let path = shards.join("lab_node.jsonl");
        let bak = shards.join("lab_node.jsonl.bak");
        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "lab",
            "formula",
            "seed=42",
            vec!["suma".into()],
            "objetivo",
            "lab",
            "lab_node",
        ));
        let healthy = graph.to_jsonl(None);
        fs::write(&bak, &healthy).unwrap();
        let engine = ImaginatorEngine::new(ImaginatorConfig {
            lab_root: dir.clone(),
            generations: 1,
            population_size: 8,
            mcts_iterations: 2,
            ..ImaginatorConfig::default()
        })
        .unwrap();
        let partial = format!("{healthy}{{\"id\":");
        for damaged in [partial.as_bytes(), &[][..], &[0xff][..]] {
            fs::write(&path, damaged).unwrap();
            let err = engine
                .imagine(&AstLogicAdapter, &graph, "interpolacion lineal")
                .unwrap_err();
            assert!(matches!(err, ImaginationError::PersistFailed { .. }));
            assert_eq!(fs::read(&path).unwrap(), damaged);
            assert_eq!(fs::read_to_string(&bak).unwrap(), healthy);
            assert_eq!(fs::read_dir(&shards).unwrap().count(), 2);
            assert!(!dir.join("outputs").exists());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn corrupt_macros_abort_reads_and_updates_without_rotating_backup() {
        let dir = workspace("macros");
        let path = dir.join("macros.jsonl");
        let bak = dir.join("macros.jsonl.bak");
        let data = MacroNode {
            macro_id: "m".into(),
            domain: "test".into(),
            canonical_signature: "x".into(),
            nodes: vec![GeneNode {
                id: 1,
                op_type: "x".into(),
                params: vec![1.0],
                symbols: vec![],
                inputs: vec![],
                causal_sources: vec![],
                origin_node: "lab".into(),
            }],
            root_id: 1,
            avg_fitness: 0.9,
            occurrence_count: 2,
            created_at: Utc::now().to_rfc3339(),
        };
        let incoming = std::slice::from_ref(&data);
        save_macros_jsonl_atomic(&path, incoming).unwrap();
        assert_eq!(try_load_macros_jsonl(&path).unwrap(), incoming);
        let healthy = fs::read_to_string(&path).unwrap();
        fs::write(&bak, &healthy).unwrap();
        let partial = format!("{healthy}{{\"macro_id\":");
        for damaged in [partial.as_bytes(), &[][..], &[0xff][..]] {
            fs::write(&path, damaged).unwrap();
            assert!(try_load_macros_jsonl(&path).is_err());
            let err = save_macros_jsonl_atomic(&path, incoming).unwrap_err();
            assert!(matches!(err, ImaginationError::PersistFailed { .. }));
            assert_eq!(fs::read(&path).unwrap(), damaged);
            assert_eq!(fs::read_to_string(&bak).unwrap(), healthy);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        }
        fs::remove_dir_all(dir).unwrap();
    }
}

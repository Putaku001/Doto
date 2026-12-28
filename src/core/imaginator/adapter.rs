//! **Universal Domain Adapter Contract (`adapter.rs`)**
//!
//! Decouples the hybrid MCTS + Parallel Evolution engine (`search.rs`) completely from any
//! specific domain. Any discipline (3D SDF geometry, AST logic/code, shaders, circuits, physics)
//! plugs into `ImaginatorEngine` purely by implementing `DomainAdapter`.

use crate::core::imaginator::genome::{ConceptGenome, GenomeConstraints};
use crate::core::mind::CausalGraph;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Failure while decoding a `ConceptGenome` DAG into a concrete domain artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeError {
    pub message: String,
}

impl DecodeError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self {
            message: msg.into(),
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DecodeError: {}", self.message)
    }
}

impl std::error::Error for DecodeError {}

/// Hard structural/mathematical rule failure. Any genome violating `validate_rules`
/// automatically receives `fitness = 0.0` (strict anti-cheat guarantee).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleViolation {
    pub rule: String,
    pub detail: String,
}

impl RuleViolation {
    pub fn new(rule: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            rule: rule.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for RuleViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RuleViolation[{}]: {}", self.rule, self.detail)
    }
}

impl std::error::Error for RuleViolation {}

/// Real, auditable multi-metric evaluation breakdown returned by `DomainAdapter::evaluate`.
/// Never a hardcoded constant; every sub-metric is measured mathematically on the decoded artifact.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvaluationReport {
    /// Final clamped fitness score in `[0.0, 1.0]`.
    pub score: f32,
    /// Named verifiable metric breakdown (each metric measured from the actual artifact).
    pub metrics: BTreeMap<String, f32>,
    /// Human-readable diagnostic summary of measured strengths/defects.
    pub summary: String,
}

impl EvaluationReport {
    pub fn zero(reason: impl Into<String>) -> Self {
        Self {
            score: 0.0,
            metrics: BTreeMap::new(),
            summary: reason.into(),
        }
    }
}

/// Universal trait separating creative search (`ImaginatorEngine`) from domain physics/semantics.
pub trait DomainAdapter: Send + Sync {
    type Artifact: Send + Sync;

    fn domain_name(&self) -> &'static str;

    /// Provides the legal operation vocabulary, arities, and parameter ranges for pure mutations.
    fn constraints(&self) -> GenomeConstraints;

    /// Extracts initial base genomes seeded from verified nodes in `CausalGraph` and the user's `goal`.
    fn seed_from_graph(&self, graph: &CausalGraph, goal: &str) -> Vec<ConceptGenome>;

    /// Decodes a `ConceptGenome` DAG into a concrete domain artifact in memory.
    fn decode(&self, genome: &ConceptGenome) -> Result<Self::Artifact, DecodeError>;

    /// Hard laws: if this returns `Err(RuleViolation)`, the genome is strictly rejected (`fitness = 0.0`).
    fn validate_rules(&self, artifact: &Self::Artifact) -> Result<(), RuleViolation>;

    /// Measures real mathematical/structural fitness (`0.0..=1.0`) against `goal`.
    fn evaluate(&self, artifact: &Self::Artifact, goal: &str) -> EvaluationReport;

    /// Exports the winning artifact to `out_dir` (inside `knowledge_lab/outputs/`).
    fn export_artifact(
        &self,
        artifact: &Self::Artifact,
        out_dir: &Path,
    ) -> Result<PathBuf, std::io::Error>;
}

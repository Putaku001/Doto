//! **Adapter 2: Pure-Rust AST Logic & Expression Synthesis (`ast_logic.rs`)**
//!
//! Proves the universality of `ImaginatorEngine`: the exact same MCTS + Parallel Evolution
//! engine synthesizes pure functional Abstract Syntax Trees (physics motion, kinetic energy,
//! interpolation/filters, quadratic formulas), validates mathematical safety (no div-by-zero,
//! no NaN/Inf, no trivial constant functions, bounded depth), evaluates against real numeric
//! input/output test cases, and exports compilable `.rs` (or Godot `.gd`) code into `knowledge_lab/outputs/`.

use crate::core::imaginator::adapter::{
    DecodeError, DomainAdapter, EvaluationReport, RuleViolation,
};
use crate::core::imaginator::assert_lab_path_isolated;
use crate::core::imaginator::genome::{ConceptGenome, GeneNode, GenomeConstraints, OpSpec};
use crate::core::mind::{normalize_key, CausalGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct AstInputs {
    pub x: f32,
    pub y: f32,
    pub t: f32,
}

#[derive(Debug, Clone)]
pub enum AstExpr {
    VarX,
    VarY,
    VarT,
    Const(f32),
    Neg(Box<AstExpr>),
    Abs(Box<AstExpr>),
    Square(Box<AstExpr>),
    Sin(Box<AstExpr>),
    Add(Box<AstExpr>, Box<AstExpr>),
    Sub(Box<AstExpr>, Box<AstExpr>),
    Mul(Box<AstExpr>, Box<AstExpr>),
    Div(Box<AstExpr>, Box<AstExpr>),
    Min(Box<AstExpr>, Box<AstExpr>),
    Max(Box<AstExpr>, Box<AstExpr>),
    Lerp(Box<AstExpr>, Box<AstExpr>, Box<AstExpr>),
}

impl AstExpr {
    /// Strict checked evaluation: rejects division by zero (`|denom| < 1e-5`) and non-finite results.
    pub fn eval_checked(&self, inp: AstInputs) -> Result<f32, RuleViolation> {
        let val = match self {
            Self::VarX => inp.x,
            Self::VarY => inp.y,
            Self::VarT => inp.t,
            Self::Const(c) => *c,
            Self::Neg(a) => -a.eval_checked(inp)?,
            Self::Abs(a) => a.eval_checked(inp)?.abs(),
            Self::Square(a) => {
                let v = a.eval_checked(inp)?;
                v * v
            }
            Self::Sin(a) => a.eval_checked(inp)?.sin(),
            Self::Add(a, b) => a.eval_checked(inp)? + b.eval_checked(inp)?,
            Self::Sub(a, b) => a.eval_checked(inp)? - b.eval_checked(inp)?,
            Self::Mul(a, b) => a.eval_checked(inp)? * b.eval_checked(inp)?,
            Self::Div(a, b) => {
                let num = a.eval_checked(inp)?;
                let den = b.eval_checked(inp)?;
                if !den.is_finite() || den.abs() < 1e-5 {
                    return Err(RuleViolation::new(
                        "no_div_by_zero",
                        format!("Division por cero detectada (denom={den})"),
                    ));
                }
                num / den
            }
            Self::Min(a, b) => a.eval_checked(inp)?.min(b.eval_checked(inp)?),
            Self::Max(a, b) => a.eval_checked(inp)?.max(b.eval_checked(inp)?),
            Self::Lerp(a, b, t) => {
                let va = a.eval_checked(inp)?;
                let vb = b.eval_checked(inp)?;
                let vt = t.eval_checked(inp)?.clamp(0.0, 1.0);
                va + (vb - va) * vt
            }
        };
        if !val.is_finite() || val.abs() > 1e7 {
            return Err(RuleViolation::new(
                "finite_output",
                format!("Salida no finita o desbordada: {val}"),
            ));
        }
        Ok(val)
    }

    pub fn node_count(&self) -> usize {
        match self {
            Self::VarX | Self::VarY | Self::VarT | Self::Const(_) => 1,
            Self::Neg(a) | Self::Abs(a) | Self::Square(a) | Self::Sin(a) => 1 + a.node_count(),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b) => 1 + a.node_count() + b.node_count(),
            Self::Lerp(a, b, c) => 1 + a.node_count() + b.node_count() + c.node_count(),
        }
    }

    pub fn depth(&self) -> usize {
        match self {
            Self::VarX | Self::VarY | Self::VarT | Self::Const(_) => 1,
            Self::Neg(a) | Self::Abs(a) | Self::Square(a) | Self::Sin(a) => 1 + a.depth(),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b) => 1 + a.depth().max(b.depth()),
            Self::Lerp(a, b, c) => 1 + a.depth().max(b.depth()).max(c.depth()),
        }
    }

    pub fn uses_variable(&self) -> bool {
        match self {
            Self::VarX | Self::VarY | Self::VarT => true,
            Self::Const(_) => false,
            Self::Neg(a) | Self::Abs(a) | Self::Square(a) | Self::Sin(a) => a.uses_variable(),
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Min(a, b)
            | Self::Max(a, b) => a.uses_variable() || b.uses_variable(),
            Self::Lerp(a, b, c) => a.uses_variable() || b.uses_variable() || c.uses_variable(),
        }
    }

    pub fn to_rust_code(&self) -> String {
        match self {
            Self::VarX => "x".to_string(),
            Self::VarY => "y".to_string(),
            Self::VarT => "t".to_string(),
            Self::Const(c) => format!("{c:.4}_f32"),
            Self::Neg(a) => format!("(-({}))", a.to_rust_code()),
            Self::Abs(a) => format!("({}).abs()", a.to_rust_code()),
            Self::Square(a) => format!("({}).powi(2)", a.to_rust_code()),
            Self::Sin(a) => format!("({}).sin()", a.to_rust_code()),
            Self::Add(a, b) => format!("({} + {})", a.to_rust_code(), b.to_rust_code()),
            Self::Sub(a, b) => format!("({} - {})", a.to_rust_code(), b.to_rust_code()),
            Self::Mul(a, b) => format!("({} * {})", a.to_rust_code(), b.to_rust_code()),
            Self::Div(a, b) => format!("({} / {})", a.to_rust_code(), b.to_rust_code()),
            Self::Min(a, b) => format!("({}).min({})", a.to_rust_code(), b.to_rust_code()),
            Self::Max(a, b) => format!("({}).max({})", a.to_rust_code(), b.to_rust_code()),
            Self::Lerp(a, b, c) => {
                let sa = a.to_rust_code();
                let sb = b.to_rust_code();
                let sc = c.to_rust_code();
                format!("({sa} + ({sb} - {sa}) * ({sc}).clamp(0.0, 1.0))")
            }
        }
    }

    pub fn to_gdscript_code(&self) -> String {
        match self {
            Self::VarX => "x".to_string(),
            Self::VarY => "y".to_string(),
            Self::VarT => "t".to_string(),
            Self::Const(c) => format!("{c:.4}"),
            Self::Neg(a) => format!("(-({}))", a.to_gdscript_code()),
            Self::Abs(a) => format!("abs({})", a.to_gdscript_code()),
            Self::Square(a) => format!("pow({}, 2.0)", a.to_gdscript_code()),
            Self::Sin(a) => format!("sin({})", a.to_gdscript_code()),
            Self::Add(a, b) => format!("({} + {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Sub(a, b) => format!("({} - {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Mul(a, b) => format!("({} * {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Div(a, b) => format!("({} / {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Min(a, b) => format!("min({}, {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Max(a, b) => format!("max({}, {})", a.to_gdscript_code(), b.to_gdscript_code()),
            Self::Lerp(a, b, c) => format!(
                "lerpf({}, {}, clampf({}, 0.0, 1.0))",
                a.to_gdscript_code(),
                b.to_gdscript_code(),
                c.to_gdscript_code()
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AstArtifact {
    pub genome_id: String,
    pub goal: String,
    pub expr: AstExpr,
    pub export_gdscript: bool,
}

#[derive(Debug, Clone, Default)]
pub struct AstLogicAdapter;

impl DomainAdapter for AstLogicAdapter {
    type Artifact = AstArtifact;

    fn domain_name(&self) -> &'static str {
        "ast_logic"
    }

    fn constraints(&self) -> GenomeConstraints {
        GenomeConstraints {
            domain: "ast_logic".to_string(),
            min_nodes: 3,
            max_nodes: 20,
            max_depth: 6,
            ops: vec![
                OpSpec {
                    op_type: "ast_var_x".into(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_var_y".into(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_var_t".into(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_const".into(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![(-6.0, 6.0)],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_square".into(),
                    min_inputs: 1,
                    max_inputs: 1,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_sin".into(),
                    min_inputs: 1,
                    max_inputs: 1,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_abs".into(),
                    min_inputs: 1,
                    max_inputs: 1,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_add".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_sub".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_mul".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_div".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_min".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_max".into(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "ast_lerp".into(),
                    min_inputs: 3,
                    max_inputs: 3,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
            ],
        }
    }

    fn seed_from_graph(&self, graph: &CausalGraph, goal: &str) -> Vec<ConceptGenome> {
        let causal_refs: Vec<String> = graph
            .nodes
            .values()
            .filter(|n| {
                let t = normalize_key(&n.topic);
                t.contains("rust")
                    || t.contains("codigo")
                    || t.contains("logica")
                    || t.contains("fisica")
            })
            .take(4)
            .map(|n| n.id.clone())
            .collect();

        let goal_tag = goal.to_string();

        // Seed 1: Linear-quadratic basis `x*x + x`
        let seed1 = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec![goal_tag.clone()],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_square".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_add".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![2, 1],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
            ],
            3,
            "lab_seed",
        );

        // Seed 2: Parametric blend `y * x + const`
        let seed2 = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec![goal_tag.clone()],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_var_y".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_mul".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![2, 1],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 4,
                    op_type: "ast_const".into(),
                    params: vec![0.5],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 5,
                    op_type: "ast_add".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![3, 4],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
            ],
            5,
            "lab_seed",
        );

        // Seed 3: Smooth interpolation / filter basis `lerp(x, y, t)`
        let seed3 = ConceptGenome::new(
            "ast_logic",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "ast_var_x".into(),
                    params: vec![],
                    symbols: vec![goal_tag],
                    inputs: vec![],
                    causal_sources: causal_refs,
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "ast_var_y".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "ast_var_t".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 4,
                    op_type: "ast_lerp".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![1, 2, 3],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
            ],
            4,
            "lab_seed",
        );

        vec![seed1, seed2, seed3]
    }

    fn decode(&self, genome: &ConceptGenome) -> Result<Self::Artifact, DecodeError> {
        if !genome.is_valid_dag(8) {
            return Err(DecodeError::new("ConceptGenome AST invalido o ciclico"));
        }
        let expr = decode_ast_node(genome, genome.root_id, 0, &mut BTreeSet::new())?;
        let goal = genome
            .nodes
            .iter()
            .find_map(|n| n.symbols.first().cloned())
            .unwrap_or_else(|| "cuadratica".to_string());
        let g_norm = normalize_key(&goal);
        let export_gdscript = g_norm.contains("godot") || g_norm.contains("gdscript");
        Ok(AstArtifact {
            genome_id: genome.id.clone(),
            goal,
            expr,
            export_gdscript,
        })
    }

    fn validate_rules(&self, artifact: &Self::Artifact) -> Result<(), RuleViolation> {
        let count = artifact.expr.node_count();
        let depth = artifact.expr.depth();
        if count < 3 {
            return Err(RuleViolation::new(
                "non_trivial_ast",
                format!("AST trivial rechazado (solo {count} nodos; minimo 3)"),
            ));
        }
        if count > 24 || depth > 6 {
            return Err(RuleViolation::new(
                "bounded_ast_complexity",
                format!("AST excede limites (nodos={count}, profundidad={depth})"),
            ));
        }
        if !artifact.expr.uses_variable() {
            return Err(RuleViolation::new(
                "no_constant_expression",
                "AST constante sin dependencias de entrada rechazado",
            ));
        }

        // Probe across real domain grid: forbid div-by-zero, NaN/Inf, AND degenerate constant outputs!
        let probe_cases = build_goal_test_cases(&artifact.goal);
        let mut outs = Vec::with_capacity(probe_cases.len());
        for (inp, _) in &probe_cases {
            let v = artifact.expr.eval_checked(*inp)?;
            outs.push(v);
        }
        let min_v = outs.iter().copied().fold(f32::INFINITY, f32::min);
        let max_v = outs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if (max_v - min_v).abs() < 1e-4 {
            return Err(RuleViolation::new(
                "non_constant_output",
                "AST produce salida constante en todo el dominio de prueba",
            ));
        }

        Ok(())
    }

    fn evaluate(&self, artifact: &Self::Artifact, goal: &str) -> EvaluationReport {
        // Strict v3.6.1-lab invariant: any artifact violating `validate_rules` ALWAYS gets exact score 0.0
        if let Err(violation) = self.validate_rules(artifact) {
            let mut metrics = BTreeMap::new();
            metrics.insert("normalized_accuracy".to_string(), 0.0);
            metrics.insert("hit_rate".to_string(), 0.0);
            metrics.insert("rmse".to_string(), 0.0);
            metrics.insert("parsimony".to_string(), 0.0);
            return EvaluationReport {
                score: 0.0,
                metrics,
                summary: violation.to_string(),
            };
        }

        let cases = build_goal_test_cases(goal);
        if cases.is_empty() {
            return EvaluationReport::zero("Sin casos de prueba");
        }

        let mut sq_err_sum = 0.0f32;
        let mut hits = 0usize;
        let targets: Vec<f32> = cases.iter().map(|(_, t)| *t).collect();
        let t_min = targets.iter().copied().fold(f32::INFINITY, f32::min);
        let t_max = targets.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let t_span = (t_max - t_min).abs().max(1.0);
        let tol = (t_span * 0.08).max(0.15);

        for (inp, target) in &cases {
            let Ok(pred) = artifact.expr.eval_checked(*inp) else {
                return EvaluationReport::zero("Fallo matematico durante evaluacion AST");
            };
            let err = (pred - *target).abs();
            sq_err_sum += err * err;
            if err <= tol {
                hits += 1;
            }
        }

        let rmse = (sq_err_sum / cases.len() as f32).sqrt();
        let normalized_accuracy = (1.0 / (1.0 + (rmse / (t_span * 0.35)))).clamp(0.0, 1.0);
        let hit_rate = (hits as f32 / cases.len() as f32).clamp(0.0, 1.0);
        let parsimony = (1.0 - ((artifact.expr.node_count() as f32 - 3.0) / 30.0)).clamp(0.3, 1.0);

        let score =
            (normalized_accuracy * 0.60 + hit_rate * 0.32 + parsimony * 0.08).clamp(0.0, 1.0);

        let mut metrics = BTreeMap::new();
        metrics.insert("normalized_accuracy".to_string(), normalized_accuracy);
        metrics.insert("hit_rate".to_string(), hit_rate);
        metrics.insert("rmse".to_string(), rmse);
        metrics.insert("parsimony".to_string(), parsimony);

        let summary = format!(
            "AST: {} | rmse={:.4} hits={}/{} ({:.0}%) acc={:.2}",
            artifact.expr.to_rust_code(),
            rmse,
            hits,
            cases.len(),
            hit_rate * 100.0,
            normalized_accuracy
        );

        EvaluationReport {
            score,
            metrics,
            summary,
        }
    }

    fn export_artifact(
        &self,
        artifact: &Self::Artifact,
        out_dir: &Path,
    ) -> Result<PathBuf, io::Error> {
        if let Err(err) = assert_lab_path_isolated(out_dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                err.to_string(),
            ));
        }
        fs::create_dir_all(out_dir)?;
        if let Err(err) = assert_lab_path_isolated(out_dir) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                err.to_string(),
            ));
        }

        let (ext, code) = if artifact.export_gdscript {
            (
                "gd",
                format!(
                    "# Doto {} Imaginator AST Logic Synthesis\n# Genome: {} | Goal: {}\n\nstatic func synthesized_rule(x: float, y: float, t: float) -> float:\n\treturn {}\n",
                    crate::core::DOTO_VERSION,
                    artifact.genome_id,
                    artifact.goal,
                    artifact.expr.to_gdscript_code()
                ),
            )
        } else {
            (
                "rs",
                format!(
                    "//! Doto {} Imaginator AST Logic Synthesis\n//! Genome: {} | Goal: {}\n\npub fn synthesized_rule(x: f32, y: f32, t: f32) -> f32 {{\n    {}\n}}\n",
                    crate::core::DOTO_VERSION,
                    artifact.genome_id,
                    artifact.goal,
                    artifact.expr.to_rust_code()
                ),
            )
        };

        let out_path = out_dir.join(format!("ast_{}.{ext}", artifact.genome_id));
        crate::core::imaginator::write_lab_artifact_verified(&out_path, code.as_bytes())
    }
}

/// Real deterministic input/output test cases derived from the user's goal specification.
pub fn build_goal_test_cases(goal: &str) -> Vec<(AstInputs, f32)> {
    let g = normalize_key(goal);
    let mut cases = Vec::new();

    let grid_x: &[f32] = &[-2.0, -1.0, -0.5, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
    let grid_y: &[f32] = &[1.0, 2.0, 3.0, 4.0, 5.0];
    let grid_t: &[f32] = &[0.0, 0.25, 0.5, 0.75, 1.0];

    if g.contains("interpolacion")
        || g.contains("lerp")
        || g.contains("suavizado")
        || g.contains("filtro")
    {
        // Real linear interpolation / low-pass filter: x + (y - x) * t
        for (i, &x) in grid_x.iter().enumerate() {
            let y = grid_y[i % grid_y.len()];
            let t = grid_t[i % grid_t.len()];
            let target = x + (y - x) * t;
            cases.push((AstInputs { x, y, t }, target));
        }
    } else if g.contains("gravedad")
        || g.contains("proyectil")
        || g.contains("caida")
        || g.contains("movimiento")
        || g.contains("fisica")
    {
        // Real projectile height / kinematics: y * x - 4.9 * x^2 (with positive time x in [0.1..2.0])
        for i in 0..12 {
            let x = 0.15 + (i as f32) * 0.16;
            let y = 4.0 + ((i % 4) as f32) * 2.0;
            let t = (i as f32) / 11.0;
            let target = y * x - 4.9 * x * x;
            cases.push((AstInputs { x, y, t }, target));
        }
    } else if g.contains("energia") || g.contains("cinetica") || g.contains("kinetic") {
        // Real kinetic energy: 0.5 * x * y^2
        for (i, &x) in grid_x.iter().enumerate() {
            let mass = x.abs() + 0.5;
            let vel = grid_y[i % grid_y.len()];
            let t = grid_t[i % grid_t.len()];
            let target = 0.5 * mass * vel * vel;
            cases.push((AstInputs { x: mass, y: vel, t }, target));
        }
    } else if g.contains("onda") || g.contains("oscilacion") || g.contains("sin") {
        // Real modulated wave: sin(x) * y
        for (i, &x) in grid_x.iter().enumerate() {
            let y = grid_y[i % grid_y.len()];
            let t = grid_t[i % grid_t.len()];
            let target = x.sin() * y;
            cases.push((AstInputs { x, y, t }, target));
        }
    } else {
        // Real quadratic target: x^2 + 2x + 1
        for (i, &x) in grid_x.iter().enumerate() {
            let y = grid_y[i % grid_y.len()];
            let t = grid_t[i % grid_t.len()];
            let target = x * x + 2.0 * x + 1.0;
            cases.push((AstInputs { x, y, t }, target));
        }
    }
    cases
}

fn decode_ast_node(
    genome: &ConceptGenome,
    node_id: u32,
    depth: usize,
    visiting: &mut BTreeSet<u32>,
) -> Result<AstExpr, DecodeError> {
    if depth > 8 || !visiting.insert(node_id) {
        return Err(DecodeError::new("Ciclo o profundidad excesiva en AST"));
    }
    let node = genome
        .node_by_id(node_id)
        .ok_or_else(|| DecodeError::new(format!("Nodo AST inexistente: {node_id}")))?;

    let expr = match node.op_type.as_str() {
        "ast_var_x" => AstExpr::VarX,
        "ast_var_y" => AstExpr::VarY,
        "ast_var_t" => AstExpr::VarT,
        "ast_const" => {
            let c = node
                .params
                .first()
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(1.0)
                .clamp(-10.0, 10.0);
            AstExpr::Const(c)
        }
        "ast_neg" => AstExpr::Neg(Box::new(decode_child(genome, node, 0, depth, visiting)?)),
        "ast_abs" => AstExpr::Abs(Box::new(decode_child(genome, node, 0, depth, visiting)?)),
        "ast_square" => AstExpr::Square(Box::new(decode_child(genome, node, 0, depth, visiting)?)),
        "ast_sin" => AstExpr::Sin(Box::new(decode_child(genome, node, 0, depth, visiting)?)),
        "ast_add" => AstExpr::Add(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_sub" => AstExpr::Sub(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_mul" => AstExpr::Mul(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_div" => AstExpr::Div(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_min" => AstExpr::Min(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_max" => AstExpr::Max(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
        ),
        "ast_lerp" => AstExpr::Lerp(
            Box::new(decode_child(genome, node, 0, depth, visiting)?),
            Box::new(decode_child(genome, node, 1, depth, visiting)?),
            Box::new(decode_child(genome, node, 2, depth, visiting)?),
        ),
        other => {
            return Err(DecodeError::new(format!(
                "Operador AST desconocido: '{other}'"
            )))
        }
    };

    visiting.remove(&node_id);
    Ok(expr)
}

fn decode_child(
    genome: &ConceptGenome,
    parent: &GeneNode,
    idx: usize,
    depth: usize,
    visiting: &mut BTreeSet<u32>,
) -> Result<AstExpr, DecodeError> {
    let cid = *parent
        .inputs
        .get(idx)
        .ok_or_else(|| DecodeError::new(format!("Falta entrada {idx} en '{}'", parent.op_type)))?;
    decode_ast_node(genome, cid, depth + 1, visiting)
}

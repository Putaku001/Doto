//! **Adapter 1: Pure-Rust Procedural 3D SDF Geometry (`sdf_3d.rs`)**
//!
//! 0% Blender, 0% Python, 0% LLM inside the creative search loop:
//! - Combines 3D Signed Distance Fields (Sphere, Capsule, Ellipsoid, SmoothUnion `smin`,
//!   Subtract, Bilateral MirrorX, Taper deformation) directly from a `ConceptGenome` DAG.
//! - Extracts a real manifold triangle mesh with analytical normals via pure-Rust **Surface Nets**.
//! - Enforces hard structural rules (`validate_rules`: rejects empty mesh, NaN/Inf, degenerate bbox,
//!   or solitary uncomposed primitives).
//! - Computes genuine multi-metric geometric fitness (`evaluate`: continuity/compactness, bilateral
//!   X symmetry, goal aspect-ratio proportions, useful topological complexity).
//! - Exports a clean Wavefront `.obj` ready to open directly in Blender or Godot inside `knowledge_lab/outputs/`.

use crate::core::imaginator::adapter::{
    DecodeError, DomainAdapter, EvaluationReport, RuleViolation,
};
use crate::core::imaginator::assert_lab_path_isolated;
use crate::core::imaginator::genome::{ConceptGenome, GeneNode, GenomeConstraints, OpSpec};
use crate::core::mind::{normalize_key, CausalGraph};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub enum SdfExpr {
    Sphere {
        center: [f32; 3],
        radius: f32,
    },
    Ellipsoid {
        center: [f32; 3],
        radii: [f32; 3],
    },
    Capsule {
        a: [f32; 3],
        b: [f32; 3],
        radius: f32,
    },
    SmoothUnion {
        left: Box<SdfExpr>,
        right: Box<SdfExpr>,
        k: f32,
    },
    Subtract {
        base: Box<SdfExpr>,
        carve: Box<SdfExpr>,
        k: f32,
    },
    MirrorX {
        child: Box<SdfExpr>,
    },
    TaperZ {
        child: Box<SdfExpr>,
        strength: f32,
    },
}

impl SdfExpr {
    /// Evaluates the signed distance at world point `p` (`<= 0` inside, `> 0` outside).
    pub fn eval(&self, p: [f32; 3]) -> f32 {
        match self {
            Self::Sphere { center, radius } => {
                let dx = p[0] - center[0];
                let dy = p[1] - center[1];
                let dz = p[2] - center[2];
                (dx * dx + dy * dy + dz * dz).sqrt() - *radius
            }
            Self::Ellipsoid { center, radii } => {
                let rx = radii[0].max(0.04);
                let ry = radii[1].max(0.04);
                let rz = radii[2].max(0.04);
                let px = p[0] - center[0];
                let py = p[1] - center[1];
                let pz = p[2] - center[2];
                let k0 = ((px / rx).powi(2) + (py / ry).powi(2) + (pz / rz).powi(2)).sqrt();
                if k0 < 1e-6 {
                    return -rx.min(ry).min(rz);
                }
                let k1 = ((px / (rx * rx)).powi(2)
                    + (py / (ry * ry)).powi(2)
                    + (pz / (rz * rz)).powi(2))
                .sqrt()
                .max(1e-6);
                k0 * (k0 - 1.0) / k1
            }
            Self::Capsule { a, b, radius } => {
                let pax = p[0] - a[0];
                let pay = p[1] - a[1];
                let paz = p[2] - a[2];
                let ab_x = b[0] - a[0];
                let ab_y = b[1] - a[1];
                let ab_z = b[2] - a[2];
                let ab_dot = (ab_x * ab_x + ab_y * ab_y + ab_z * ab_z).max(1e-6);
                let h = ((pax * ab_x + pay * ab_y + paz * ab_z) / ab_dot).clamp(0.0, 1.0);
                let dx = pax - ab_x * h;
                let dy = pay - ab_y * h;
                let dz = paz - ab_z * h;
                (dx * dx + dy * dy + dz * dz).sqrt() - *radius
            }
            Self::SmoothUnion { left, right, k } => {
                let d1 = left.eval(p);
                let d2 = right.eval(p);
                smin_poly(d1, d2, k.clamp(0.02, 0.55))
            }
            Self::Subtract { base, carve, k } => {
                let d1 = base.eval(p);
                let d2 = carve.eval(p);
                smax_poly(d1, -d2, k.clamp(0.01, 0.30))
            }
            Self::MirrorX { child } => child.eval([p[0].abs(), p[1], p[2]]),
            Self::TaperZ { child, strength } => {
                let scale = (1.0 + strength.clamp(-0.35, 0.35) * p[2]).clamp(0.55, 1.65);
                child.eval([p[0] * scale, p[1] * scale, p[2]]) / scale.max(1.0)
            }
        }
    }

    pub fn normal(&self, p: [f32; 3]) -> [f32; 3] {
        let eps = 0.005;
        let gx = self.eval([p[0] + eps, p[1], p[2]]) - self.eval([p[0] - eps, p[1], p[2]]);
        let gy = self.eval([p[0], p[1] + eps, p[2]]) - self.eval([p[0], p[1] - eps, p[2]]);
        let gz = self.eval([p[0], p[1], p[2] + eps]) - self.eval([p[0], p[1], p[2] - eps]);
        let len = (gx * gx + gy * gy + gz * gz).sqrt();
        if len > 1e-6 && len.is_finite() {
            [gx / len, gy / len, gz / len]
        } else {
            [0.0, 0.0, 1.0]
        }
    }

    pub fn stats(&self) -> SdfStats {
        let mut s = SdfStats::default();
        self.collect_stats(&mut s);
        s
    }

    fn collect_stats(&self, s: &mut SdfStats) {
        match self {
            Self::Sphere { .. } | Self::Ellipsoid { .. } | Self::Capsule { .. } => {
                s.primitive_count += 1;
            }
            Self::SmoothUnion { left, right, .. } => {
                s.composition_ops += 1;
                left.collect_stats(s);
                right.collect_stats(s);
            }
            Self::Subtract { base, carve, .. } => {
                s.composition_ops += 1;
                s.has_deformation_or_carve = true;
                base.collect_stats(s);
                carve.collect_stats(s);
            }
            Self::MirrorX { child } => {
                s.has_symmetry = true;
                s.composition_ops += 1;
                child.collect_stats(s);
            }
            Self::TaperZ { child, .. } => {
                s.has_deformation_or_carve = true;
                child.collect_stats(s);
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SdfStats {
    pub primitive_count: usize,
    pub composition_ops: usize,
    pub has_symmetry: bool,
    pub has_deformation_or_carve: bool,
}

fn smin_poly(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k.max(1e-5);
    a.min(b) - h * h * k * 0.25
}

fn smax_poly(a: f32, b: f32, k: f32) -> f32 {
    -smin_poly(-a, -b, k)
}

/// Real extracted 3D triangle mesh + originating SDF expression.
#[derive(Debug, Clone)]
pub struct Sdf3dArtifact {
    pub genome_id: String,
    pub expr: SdfExpr,
    pub stats: SdfStats,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
}

#[derive(Debug, Clone)]
pub struct Sdf3dAdapter {
    pub search_grid: [usize; 3],
    pub export_grid: [usize; 3],
}

impl Default for Sdf3dAdapter {
    fn default() -> Self {
        Self {
            search_grid: [18, 18, 22],
            export_grid: [30, 30, 36],
        }
    }
}

impl DomainAdapter for Sdf3dAdapter {
    type Artifact = Sdf3dArtifact;

    fn domain_name(&self) -> &'static str {
        "sdf_3d"
    }

    fn constraints(&self) -> GenomeConstraints {
        GenomeConstraints {
            domain: "sdf_3d".to_string(),
            min_nodes: 3,
            max_nodes: 18,
            max_depth: 7,
            ops: vec![
                // Leaf primitives (params: cx, cy, cz, r1, r2, r3 / endpoint)
                OpSpec {
                    op_type: "sdf_sphere".to_string(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![(-0.65, 0.65), (-0.45, 0.45), (-0.95, 0.95), (0.14, 0.55)],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "sdf_ellipsoid".to_string(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![
                        (-0.55, 0.55),
                        (-0.40, 0.40),
                        (-0.95, 0.95),
                        (0.12, 0.55),
                        (0.12, 0.50),
                        (0.16, 0.72),
                    ],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "sdf_capsule".to_string(),
                    min_inputs: 0,
                    max_inputs: 0,
                    param_bounds: vec![
                        (-0.55, 0.55),
                        (-0.35, 0.35),
                        (-0.95, 0.70),
                        (-0.55, 0.55),
                        (-0.35, 0.35),
                        (-0.60, 1.05),
                        (0.08, 0.34),
                    ],
                    symbol_choices: vec![],
                },
                // Composite & symmetry operators
                OpSpec {
                    op_type: "sdf_smin".to_string(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![(0.05, 0.38)],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "sdf_subtract".to_string(),
                    min_inputs: 2,
                    max_inputs: 2,
                    param_bounds: vec![(0.02, 0.20)],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "sdf_mirror_x".to_string(),
                    min_inputs: 1,
                    max_inputs: 1,
                    param_bounds: vec![],
                    symbol_choices: vec![],
                },
                OpSpec {
                    op_type: "sdf_taper_z".to_string(),
                    min_inputs: 1,
                    max_inputs: 1,
                    param_bounds: vec![(-0.28, 0.28)],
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
                t.contains("blender")
                    || t.contains("anatomia")
                    || t.contains("3d")
                    || t.contains("escultura")
            })
            .take(4)
            .map(|n| n.id.clone())
            .collect();

        let goal_norm = normalize_key(goal);
        let target_hw = target_height_width_ratio(&goal_norm);

        // Seed 1: Organic bilateral silhouette (torso + head + mirrored limbs/shoulders)
        let seed1 = ConceptGenome::new(
            "sdf_3d",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "sdf_ellipsoid".into(),
                    params: vec![
                        0.0,
                        0.0,
                        0.0,
                        0.34,
                        0.24,
                        (0.42 * target_hw / 1.45).clamp(0.28, 0.72),
                    ],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "sdf_sphere".into(),
                    params: vec![0.0, 0.0, 0.62, 0.26],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "sdf_capsule".into(),
                    params: vec![0.26, 0.0, 0.22, 0.42, 0.02, -0.35, 0.13],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 4,
                    op_type: "sdf_mirror_x".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![3],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 5,
                    op_type: "sdf_smin".into(),
                    params: vec![0.18],
                    symbols: vec![],
                    inputs: vec![1, 2],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 6,
                    op_type: "sdf_smin".into(),
                    params: vec![0.14],
                    symbols: vec![],
                    inputs: vec![5, 4],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
            ],
            6,
            "lab_seed",
        );

        // Seed 2: Tapered sculptural form with carved hollow & symmetric side ridges
        let seed2 = ConceptGenome::new(
            "sdf_3d",
            vec![
                GeneNode {
                    id: 1,
                    op_type: "sdf_capsule".into(),
                    params: vec![0.0, 0.0, -0.58, 0.0, 0.0, 0.62, 0.30],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: causal_refs.clone(),
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 2,
                    op_type: "sdf_ellipsoid".into(),
                    params: vec![0.26, 0.0, 0.18, 0.22, 0.18, 0.34],
                    symbols: vec![],
                    inputs: vec![],
                    causal_sources: causal_refs,
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 3,
                    op_type: "sdf_mirror_x".into(),
                    params: vec![],
                    symbols: vec![],
                    inputs: vec![2],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 4,
                    op_type: "sdf_smin".into(),
                    params: vec![0.20],
                    symbols: vec![],
                    inputs: vec![1, 3],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
                GeneNode {
                    id: 5,
                    op_type: "sdf_taper_z".into(),
                    params: vec![0.14],
                    symbols: vec![],
                    inputs: vec![4],
                    causal_sources: vec![],
                    origin_node: "lab_seed".into(),
                },
            ],
            5,
            "lab_seed",
        );

        vec![seed1, seed2]
    }

    fn decode(&self, genome: &ConceptGenome) -> Result<Self::Artifact, DecodeError> {
        if !genome.is_valid_dag(10) {
            return Err(DecodeError::new("ConceptGenome SDF no es un DAG valido"));
        }
        let expr = decode_sdf_node(genome, genome.root_id, 0, &mut BTreeSet::new())?;
        let stats = expr.stats();
        let mesh = extract_surface_nets(
            &expr,
            self.search_grid,
            [-1.45, -1.45, -1.70],
            [1.45, 1.45, 1.70],
        );
        Ok(Sdf3dArtifact {
            genome_id: genome.id.clone(),
            expr,
            stats,
            vertices: mesh.vertices,
            normals: mesh.normals,
            triangles: mesh.triangles,
            bbox_min: mesh.bbox_min,
            bbox_max: mesh.bbox_max,
        })
    }

    fn validate_rules(&self, artifact: &Self::Artifact) -> Result<(), RuleViolation> {
        if artifact.vertices.len() < 24 || artifact.triangles.len() < 24 {
            return Err(RuleViolation::new(
                "non_empty_mesh",
                format!(
                    "Malla vacia o demasiado escasa ({} verts, {} tris)",
                    artifact.vertices.len(),
                    artifact.triangles.len()
                ),
            ));
        }

        for v in &artifact.vertices {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Err(RuleViolation::new(
                    "finite_vertices",
                    "Vertice NaN o infinito detectado",
                ));
            }
        }

        let span_x = artifact.bbox_max[0] - artifact.bbox_min[0];
        let span_y = artifact.bbox_max[1] - artifact.bbox_min[1];
        let span_z = artifact.bbox_max[2] - artifact.bbox_min[2];
        if span_x < 0.08
            || span_y < 0.08
            || span_z < 0.08
            || span_x > 16.0
            || span_y > 16.0
            || span_z > 16.0
        {
            return Err(RuleViolation::new(
                "valid_bounding_box",
                format!("Bounding box degenerado: ({span_x:.3}, {span_y:.3}, {span_z:.3})"),
            ));
        }

        // Strict Anti-Cheat Rule: reject solitary primitive without real composition!
        // Requires >= 3 composed primitives OR (symmetry + deformation with >= 2 primitives).
        let composed_enough = artifact.stats.primitive_count >= 3
            || (artifact.stats.primitive_count >= 2
                && artifact.stats.has_symmetry
                && artifact.stats.has_deformation_or_carve);
        if !composed_enough || artifact.stats.composition_ops == 0 {
            return Err(RuleViolation::new(
                "no_solitary_primitive",
                format!(
                    "Primitiva solitaria/insuficiente rechazada (primitivas={}, ops_comp={}, simetria={}, deform={})",
                    artifact.stats.primitive_count,
                    artifact.stats.composition_ops,
                    artifact.stats.has_symmetry,
                    artifact.stats.has_deformation_or_carve
                ),
            ));
        }

        Ok(())
    }

    fn evaluate(&self, artifact: &Self::Artifact, goal: &str) -> EvaluationReport {
        // Strict v3.6.1-lab invariant: any artifact violating `validate_rules` ALWAYS gets exact score 0.0
        if let Err(violation) = self.validate_rules(artifact) {
            let mut metrics = BTreeMap::new();
            metrics.insert("compactness_continuity".to_string(), 0.0);
            metrics.insert("bilateral_symmetry_x".to_string(), 0.0);
            metrics.insert("proportion_match".to_string(), 0.0);
            metrics.insert("topological_complexity".to_string(), 0.0);
            return EvaluationReport {
                score: 0.0,
                metrics,
                summary: violation.to_string(),
            };
        }

        // (a) Continuity & compactness: fraction of vertices belonging to the largest connected mesh component
        let continuity = largest_component_ratio(artifact.vertices.len(), &artifact.triangles);

        // (b) Bilateral symmetry in X: average |sdf(-x, y, z)| sampled across extracted surface vertices
        let step = (artifact.vertices.len() / 160).max(1);
        let mut sym_err_sum = 0.0f32;
        let mut sym_samples = 0usize;
        for v in artifact.vertices.iter().step_by(step) {
            let mirrored = artifact.expr.eval([-v[0], v[1], v[2]]).abs();
            if mirrored.is_finite() {
                sym_err_sum += mirrored;
                sym_samples += 1;
            }
        }
        let mean_sym_err = if sym_samples > 0 {
            sym_err_sum / sym_samples as f32
        } else {
            1.0
        };
        let bilateral_symmetry_x = (-mean_sym_err * 6.5).exp().clamp(0.0, 1.0);

        // (c) Goal target proportion compliance (height/width ratio + depth sanity)
        let span_x = (artifact.bbox_max[0] - artifact.bbox_min[0]).max(0.05);
        let span_y = (artifact.bbox_max[1] - artifact.bbox_min[1]).max(0.05);
        let span_z = (artifact.bbox_max[2] - artifact.bbox_min[2]).max(0.05);
        let actual_hw = span_z / span_x;
        let target_hw = target_height_width_ratio(&normalize_key(goal));
        let rel_err = ((actual_hw - target_hw) / target_hw.max(0.25)).abs();
        let proportion_match = (-rel_err * 1.8).exp().clamp(0.0, 1.0);
        let depth_balance = (1.0 - ((span_y / span_x) - 0.72).abs()).clamp(0.2, 1.0);
        let proportion_score = (proportion_match * 0.78 + depth_balance * 0.22).clamp(0.0, 1.0);

        // (d) Useful topological complexity: rewards composed multi-primitive geometry & healthy triangle count
        let tri_norm = ((artifact.triangles.len() as f32) / 900.0).clamp(0.15, 1.0);
        let comp_norm = ((artifact.stats.primitive_count as f32) / 5.0).clamp(0.25, 1.0);
        let detail_bonus = if artifact.stats.has_deformation_or_carve {
            0.12
        } else {
            0.0
        };
        let topological_complexity =
            (tri_norm * 0.48 + comp_norm * 0.42 + detail_bonus).clamp(0.0, 1.0);

        let score = (continuity * 0.28
            + bilateral_symmetry_x * 0.28
            + proportion_score * 0.26
            + topological_complexity * 0.18)
            .clamp(0.0, 1.0);

        let mut metrics = BTreeMap::new();
        metrics.insert("compactness_continuity".to_string(), continuity);
        metrics.insert("bilateral_symmetry_x".to_string(), bilateral_symmetry_x);
        metrics.insert("proportion_match".to_string(), proportion_score);
        metrics.insert("topological_complexity".to_string(), topological_complexity);

        let summary = format!(
            "SDF 3D: {} verts, {} tris | cont={:.2} symX={:.2} prop={:.2} (H/W={:.2} vs {:.2}) topo={:.2}",
            artifact.vertices.len(),
            artifact.triangles.len(),
            continuity,
            bilateral_symmetry_x,
            proportion_score,
            actual_hw,
            target_hw,
            topological_complexity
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

        // Re-extract at crisp high resolution for exported `.obj` usable in Blender / Godot
        let hires = extract_surface_nets(
            &artifact.expr,
            self.export_grid,
            [-1.45, -1.45, -1.70],
            [1.45, 1.45, 1.70],
        );
        let (verts, norms, tris) = if hires.vertices.len() >= 24 && hires.triangles.len() >= 24 {
            (&hires.vertices, &hires.normals, &hires.triangles)
        } else {
            (&artifact.vertices, &artifact.normals, &artifact.triangles)
        };

        let mut obj = String::with_capacity(verts.len() * 48 + tris.len() * 32);
        let _ = writeln!(
            obj,
            "# Doto {} Imaginator SDF 3D Procedural Mesh",
            crate::core::DOTO_VERSION
        );
        let _ = writeln!(
            obj,
            "# Genome: {} | Verts: {} | Tris: {}",
            artifact.genome_id,
            verts.len(),
            tris.len()
        );
        let _ = writeln!(obj, "o doto_imagined_{}", artifact.genome_id);

        for v in verts {
            let _ = writeln!(obj, "v {:.5} {:.5} {:.5}", v[0], v[1], v[2]);
        }
        for n in norms {
            let _ = writeln!(obj, "vn {:.5} {:.5} {:.5}", n[0], n[1], n[2]);
        }
        for t in tris {
            let a = t[0] + 1;
            let b = t[1] + 1;
            let c = t[2] + 1;
            let _ = writeln!(obj, "f {a}//{a} {b}//{b} {c}//{c}");
        }

        let filename = format!("sdf3d_{}.obj", artifact.genome_id);
        let out_path = out_dir.join(filename);
        crate::core::imaginator::write_lab_artifact_verified(&out_path, obj.as_bytes())
    }
}

fn target_height_width_ratio(goal_norm: &str) -> f32 {
    if goal_norm.contains("espada") || goal_norm.contains("sword") || goal_norm.contains("lanza") {
        3.2
    } else if goal_norm.contains("personaje")
        || goal_norm.contains("character")
        || goal_norm.contains("humanoide")
        || goal_norm.contains("cuerpo")
    {
        2.15
    } else if goal_norm.contains("busto")
        || goal_norm.contains("bust")
        || goal_norm.contains("torso")
    {
        1.45
    } else if goal_norm.contains("craneo")
        || goal_norm.contains("rostro")
        || goal_norm.contains("cabeza")
    {
        1.25
    } else if goal_norm.contains("vasija")
        || goal_norm.contains("torre")
        || goal_norm.contains("estatua")
    {
        1.75
    } else {
        1.50
    }
}

fn decode_sdf_node(
    genome: &ConceptGenome,
    node_id: u32,
    depth: usize,
    visiting: &mut BTreeSet<u32>,
) -> Result<SdfExpr, DecodeError> {
    if depth > 12 || !visiting.insert(node_id) {
        return Err(DecodeError::new("Ciclo o profundidad excesiva en DAG SDF"));
    }
    let node = genome
        .node_by_id(node_id)
        .ok_or_else(|| DecodeError::new(format!("Nodo SDF inexistente: {node_id}")))?;

    let p = |idx: usize, default: f32| -> f32 {
        node.params
            .get(idx)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    };

    let expr = match node.op_type.as_str() {
        "sdf_sphere" => SdfExpr::Sphere {
            center: [p(0, 0.0), p(1, 0.0), p(2, 0.0)],
            radius: p(3, 0.30).clamp(0.06, 0.90),
        },
        "sdf_ellipsoid" => SdfExpr::Ellipsoid {
            center: [p(0, 0.0), p(1, 0.0), p(2, 0.0)],
            radii: [
                p(3, 0.28).clamp(0.06, 0.90),
                p(4, 0.24).clamp(0.06, 0.90),
                p(5, 0.36).clamp(0.06, 1.10),
            ],
        },
        "sdf_capsule" => SdfExpr::Capsule {
            a: [p(0, 0.0), p(1, 0.0), p(2, -0.35)],
            b: [p(3, 0.0), p(4, 0.0), p(5, 0.35)],
            radius: p(6, 0.16).clamp(0.05, 0.55),
        },
        "sdf_smin" => {
            if node.inputs.len() < 2 {
                return Err(DecodeError::new("sdf_smin requiere 2 entradas"));
            }
            let left = decode_sdf_node(genome, node.inputs[0], depth + 1, visiting)?;
            let right = decode_sdf_node(genome, node.inputs[1], depth + 1, visiting)?;
            SdfExpr::SmoothUnion {
                left: Box::new(left),
                right: Box::new(right),
                k: p(0, 0.16).clamp(0.02, 0.55),
            }
        }
        "sdf_subtract" => {
            if node.inputs.len() < 2 {
                return Err(DecodeError::new("sdf_subtract requiere 2 entradas"));
            }
            let base = decode_sdf_node(genome, node.inputs[0], depth + 1, visiting)?;
            let carve = decode_sdf_node(genome, node.inputs[1], depth + 1, visiting)?;
            SdfExpr::Subtract {
                base: Box::new(base),
                carve: Box::new(carve),
                k: p(0, 0.08).clamp(0.01, 0.30),
            }
        }
        "sdf_mirror_x" => {
            if node.inputs.is_empty() {
                return Err(DecodeError::new("sdf_mirror_x requiere 1 entrada"));
            }
            let child = decode_sdf_node(genome, node.inputs[0], depth + 1, visiting)?;
            SdfExpr::MirrorX {
                child: Box::new(child),
            }
        }
        "sdf_taper_z" => {
            if node.inputs.is_empty() {
                return Err(DecodeError::new("sdf_taper_z requiere 1 entrada"));
            }
            let child = decode_sdf_node(genome, node.inputs[0], depth + 1, visiting)?;
            SdfExpr::TaperZ {
                child: Box::new(child),
                strength: p(0, 0.12).clamp(-0.35, 0.35),
            }
        }
        other => {
            return Err(DecodeError::new(format!(
                "Operador SDF desconocido: '{other}'"
            )));
        }
    };

    visiting.remove(&node_id);
    Ok(expr)
}

struct ExtractedMesh {
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    bbox_min: [f32; 3],
    bbox_max: [f32; 3],
}

/// Pure-Rust Surface Nets isosurface extractor: generates smooth watertight triangle meshes
/// from any 3D Signed Distance Field without lookup tables or external binaries.
fn extract_surface_nets(
    expr: &SdfExpr,
    grid: [usize; 3],
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> ExtractedMesh {
    let [nx, ny, nz] = grid;
    let dx = (bmax[0] - bmin[0]) / nx as f32;
    let dy = (bmax[1] - bmin[1]) / ny as f32;
    let dz = (bmax[2] - bmin[2]) / nz as f32;

    let sx = nx + 1;
    let sy = ny + 1;
    let sz = nz + 1;
    let gidx = |ix: usize, iy: usize, iz: usize| (ix * sy + iy) * sz + iz;
    let cidx = |cx: usize, cy: usize, cz: usize| (cx * ny + cy) * nz + cz;

    let mut field = vec![0.0f32; sx * sy * sz];
    for ix in 0..sx {
        let x = bmin[0] + ix as f32 * dx;
        for iy in 0..sy {
            let y = bmin[1] + iy as f32 * dy;
            for iz in 0..sz {
                let z = bmin[2] + iz as f32 * dz;
                field[gidx(ix, iy, iz)] = expr.eval([x, y, z]);
            }
        }
    }

    const CORNER_OFFSETS: [[usize; 3]; 8] = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ];
    const CUBE_EDGES: [(usize, usize); 12] = [
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];

    let mut cell_vert: Vec<Option<u32>> = vec![None; nx * ny * nz];
    let mut vertices: Vec<[f32; 3]> = Vec::new();
    let mut normals: Vec<[f32; 3]> = Vec::new();
    let mut out_min = [f32::INFINITY; 3];
    let mut out_max = [f32::NEG_INFINITY; 3];

    for cx in 0..nx {
        for cy in 0..ny {
            for cz in 0..nz {
                let mut vals = [0.0f32; 8];
                let mut inside = 0usize;
                for (i, off) in CORNER_OFFSETS.iter().enumerate() {
                    let v = field[gidx(cx + off[0], cy + off[1], cz + off[2])];
                    vals[i] = v;
                    if v <= 0.0 {
                        inside += 1;
                    }
                }
                if inside == 0 || inside == 8 {
                    continue;
                }

                let mut sum = [0.0f32; 3];
                let mut crossings = 0u32;
                for &(a, b) in &CUBE_EDGES {
                    let va = vals[a];
                    let vb = vals[b];
                    if (va <= 0.0) != (vb <= 0.0) {
                        let denom = va - vb;
                        let t = if denom.abs() > 1e-6 {
                            (va / denom).clamp(0.0, 1.0)
                        } else {
                            0.5
                        };
                        let oa = CORNER_OFFSETS[a];
                        let ob = CORNER_OFFSETS[b];
                        let px = bmin[0]
                            + ((cx + oa[0]) as f32 + t * (ob[0] as f32 - oa[0] as f32)) * dx;
                        let py = bmin[1]
                            + ((cy + oa[1]) as f32 + t * (ob[1] as f32 - oa[1] as f32)) * dy;
                        let pz = bmin[2]
                            + ((cz + oa[2]) as f32 + t * (ob[2] as f32 - oa[2] as f32)) * dz;
                        sum[0] += px;
                        sum[1] += py;
                        sum[2] += pz;
                        crossings += 1;
                    }
                }

                if crossings > 0 {
                    let pos = [
                        sum[0] / crossings as f32,
                        sum[1] / crossings as f32,
                        sum[2] / crossings as f32,
                    ];
                    let vid = vertices.len() as u32;
                    cell_vert[cidx(cx, cy, cz)] = Some(vid);
                    vertices.push(pos);
                    normals.push(expr.normal(pos));
                    for axis in 0..3 {
                        out_min[axis] = out_min[axis].min(pos[axis]);
                        out_max[axis] = out_max[axis].max(pos[axis]);
                    }
                }
            }
        }
    }

    let mut triangles: Vec<[u32; 3]> = Vec::new();
    let emit_quad = |tris: &mut Vec<[u32; 3]>, q: [Option<u32>; 4], flip: bool| {
        if let [Some(v0), Some(v1), Some(v2), Some(v3)] = q {
            if flip {
                tris.push([v0, v2, v1]);
                tris.push([v0, v3, v2]);
            } else {
                tris.push([v0, v1, v2]);
                tris.push([v0, v2, v3]);
            }
        }
    };

    // X-axis interior edges
    for ix in 0..nx {
        for iy in 1..ny {
            for iz in 1..nz {
                let v0 = field[gidx(ix, iy, iz)];
                let v1 = field[gidx(ix + 1, iy, iz)];
                if (v0 <= 0.0) != (v1 <= 0.0) {
                    emit_quad(
                        &mut triangles,
                        [
                            cell_vert[cidx(ix, iy - 1, iz - 1)],
                            cell_vert[cidx(ix, iy, iz - 1)],
                            cell_vert[cidx(ix, iy, iz)],
                            cell_vert[cidx(ix, iy - 1, iz)],
                        ],
                        v0 > 0.0,
                    );
                }
            }
        }
    }

    // Y-axis interior edges
    for ix in 1..nx {
        for iy in 0..ny {
            for iz in 1..nz {
                let v0 = field[gidx(ix, iy, iz)];
                let v1 = field[gidx(ix, iy + 1, iz)];
                if (v0 <= 0.0) != (v1 <= 0.0) {
                    emit_quad(
                        &mut triangles,
                        [
                            cell_vert[cidx(ix - 1, iy, iz - 1)],
                            cell_vert[cidx(ix - 1, iy, iz)],
                            cell_vert[cidx(ix, iy, iz)],
                            cell_vert[cidx(ix, iy, iz - 1)],
                        ],
                        v0 > 0.0,
                    );
                }
            }
        }
    }

    // Z-axis interior edges
    for ix in 1..nx {
        for iy in 1..ny {
            for iz in 0..nz {
                let v0 = field[gidx(ix, iy, iz)];
                let v1 = field[gidx(ix, iy, iz + 1)];
                if (v0 <= 0.0) != (v1 <= 0.0) {
                    emit_quad(
                        &mut triangles,
                        [
                            cell_vert[cidx(ix - 1, iy - 1, iz)],
                            cell_vert[cidx(ix, iy - 1, iz)],
                            cell_vert[cidx(ix, iy, iz)],
                            cell_vert[cidx(ix - 1, iy, iz)],
                        ],
                        v0 > 0.0,
                    );
                }
            }
        }
    }

    if vertices.is_empty() {
        out_min = [0.0; 3];
        out_max = [0.0; 3];
    }

    ExtractedMesh {
        vertices,
        normals,
        triangles,
        bbox_min: out_min,
        bbox_max: out_max,
    }
}

fn largest_component_ratio(vert_count: usize, triangles: &[[u32; 3]]) -> f32 {
    if vert_count == 0 || triangles.is_empty() {
        return 0.0;
    }
    let mut parent: Vec<usize> = (0..vert_count).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let mut union = |a: usize, b: usize| {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[ra] = rb;
        }
    };
    for &[a, b, c] in triangles {
        let (ai, bi, ci) = (a as usize, b as usize, c as usize);
        if ai < vert_count && bi < vert_count && ci < vert_count {
            union(ai, bi);
            union(bi, ci);
        }
    }
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for i in 0..vert_count {
        let r = find(&mut parent, i);
        *counts.entry(r).or_insert(0) += 1;
    }
    let largest = counts.values().copied().max().unwrap_or(0);
    (largest as f32 / vert_count as f32).clamp(0.0, 1.0)
}

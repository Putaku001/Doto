use crate::brain::guardrail::check_json_no_python;
use crate::brain::json_tolerant::{
    deserialize_tolerant_f32, deserialize_tolerant_string, deserialize_tolerant_struct_vec,
};
use crate::brain::planner::{normalize_spanish, slugify, FinalExamRequest};
use crate::brain::{Brain, ImageInput};
use crate::eyes::capture::capture_blender_frame;
use crate::eyes::{
    build_comparison_collage, build_comparison_collage_from_images, build_head_zoom_collage,
    enforce_binary_verdict_invariant, BinaryVerdict, Eyes, PhaseBinaryCritique, COLLAGE_HEIGHT,
    COLLAGE_WIDTH,
};
use crate::hands::bridge::{
    clamp_anchor_offset_rel, evaluate_production_readiness, find_floating_objects, BlenderBridge,
    BridgeToolCall, ProductionReadiness, BRIDGE_TOOLS_PROMPT,
};
use crate::hands::KillSwitch;
use crate::knowledge::{write_json_atomic, KnowledgeStore};
use crate::learning::character_research::{
    format_dossier_for_prompt, research_character_dossier, ArtStyle, CharacterDossier,
};
use crate::learning::sources::ResearchFetcher;
use crate::v_art::error_memory::ArtErrorMemory;
use crate::v_art::multi_ref::{
    verify_character_existence, ExistenceVerdict, LoadedMultiRefs, MultiRefManifest, RefZone,
};
use crate::v_art::trainer::{run_art_training_module, TrainingModule};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutfitBaseParams {
    #[serde(default = "default_upper_style", deserialize_with = "deserialize_tolerant_string")]
    pub upper_style: String,
    #[serde(default = "default_lower_style", deserialize_with = "deserialize_tolerant_string")]
    pub lower_style: String,
    #[serde(default = "default_true")]
    pub has_boots: bool,
    #[serde(default)]
    pub has_cape: bool,
    #[serde(default)]
    pub has_suspenders: bool,
    #[serde(default)]
    pub has_gloves: bool,
    #[serde(default)]
    pub has_leggings: bool,
    #[serde(default = "default_cape_len", deserialize_with = "deserialize_tolerant_f32")]
    pub cape_length: f32,
    #[serde(default = "default_skirt_flare", deserialize_with = "deserialize_tolerant_f32")]
    pub skirt_flare: f32,
}

fn default_upper_style() -> String {
    "fitted_top".to_string()
}
fn default_lower_style() -> String {
    "pleated_skirt".to_string()
}
fn default_true() -> bool {
    true
}
fn default_cape_len() -> f32 {
    0.45
}
fn default_skirt_flare() -> f32 {
    0.55
}

impl Default for OutfitBaseParams {
    fn default() -> Self {
        Self {
            upper_style: default_upper_style(),
            lower_style: default_lower_style(),
            has_boots: true,
            has_cape: false,
            has_suspenders: false,
            has_gloves: false,
            has_leggings: false,
            cape_length: default_cape_len(),
            skirt_flare: default_skirt_flare(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BodyParams {
    #[serde(default = "default_gender", deserialize_with = "deserialize_tolerant_string")]
    pub gender: String,
    #[serde(default = "default_height", deserialize_with = "deserialize_tolerant_f32")]
    pub total_height: f32,
    #[serde(default = "default_head_ratio", deserialize_with = "deserialize_tolerant_f32")]
    pub head_to_body_ratio: f32,
    #[serde(default = "default_chin", deserialize_with = "deserialize_tolerant_f32")]
    pub chin_sharpness: f32,
    #[serde(default = "default_jaw", deserialize_with = "deserialize_tolerant_f32")]
    pub jaw_width: f32,
    #[serde(default = "default_shoulder", deserialize_with = "deserialize_tolerant_f32")]
    pub shoulder_width: f32,
    #[serde(default = "default_waist", deserialize_with = "deserialize_tolerant_f32")]
    pub waist_ratio: f32,
    #[serde(default = "default_hip", deserialize_with = "deserialize_tolerant_f32")]
    pub hip_ratio: f32,
    #[serde(default = "default_limb", deserialize_with = "deserialize_tolerant_f32")]
    pub limb_slenderness: f32,
    #[serde(default)]
    pub outfit_base: OutfitBaseParams,
}

fn default_gender() -> String {
    "female".to_string()
}
fn default_height() -> f32 {
    1.65
}
fn default_head_ratio() -> f32 {
    6.5
}
fn default_chin() -> f32 {
    0.45
}
fn default_jaw() -> f32 {
    0.90
}
fn default_shoulder() -> f32 {
    1.48
}
fn default_waist() -> f32 {
    0.65
}
fn default_hip() -> f32 {
    0.98
}
fn default_limb() -> f32 {
    0.90
}

impl Default for BodyParams {
    fn default() -> Self {
        Self {
            gender: default_gender(),
            total_height: default_height(),
            head_to_body_ratio: default_head_ratio(),
            chin_sharpness: default_chin(),
            jaw_width: default_jaw(),
            shoulder_width: default_shoulder(),
            waist_ratio: default_waist(),
            hip_ratio: default_hip(),
            limb_slenderness: default_limb(),
            outfit_base: OutfitBaseParams::default(),
        }
    }
}

impl BodyParams {
    pub fn sanitized(&self) -> Self {
        let mut s = self.clone();
        let g = s.gender.trim().to_ascii_lowercase();
        s.gender = if g == "male" {
            "male".to_string()
        } else {
            "female".to_string()
        };
        s.total_height = clamp_or(s.total_height, 1.15, 2.25, 1.65);
        s.head_to_body_ratio = clamp_or(s.head_to_body_ratio, 4.8, 8.2, 6.5);
        s.chin_sharpness = clamp_or(s.chin_sharpness, 0.0, 1.0, 0.45);
        s.jaw_width = clamp_or(s.jaw_width, 0.65, 1.20, 0.90);
        s.shoulder_width = clamp_or(s.shoulder_width, 1.05, 2.25, 1.48);
        s.waist_ratio = clamp_or(s.waist_ratio, 0.48, 1.05, 0.65);
        s.hip_ratio = clamp_or(s.hip_ratio, 0.70, 1.32, 0.98);
        s.limb_slenderness = clamp_or(s.limb_slenderness, 0.62, 1.35, 0.90);
        s.outfit_base.cape_length = clamp_or(s.outfit_base.cape_length, 0.15, 1.0, 0.45);
        s.outfit_base.skirt_flare = clamp_or(s.outfit_base.skirt_flare, 0.10, 1.0, 0.55);
        s
    }

    pub fn to_anatomical_base_value(
        &self,
        art_style: ArtStyle,
        eye_color: &str,
        expression: &str,
        skip_default_ears: bool,
    ) -> Value {
        let s = self.sanitized();
        json!({
            "gender": s.gender,
            "style": art_style.as_str(),
            "total_height": s.total_height,
            "eye_color": hex_or(eye_color, &default_eyes_hex()),
            "expression": expression,
            "skip_default_ears": skip_default_ears,
            "proportions": {
                "head_to_body_ratio": s.head_to_body_ratio,
                "chin_sharpness": s.chin_sharpness,
                "jaw_width": s.jaw_width,
                "shoulder_width": s.shoulder_width,
                "waist_ratio": s.waist_ratio,
                "hip_ratio": s.hip_ratio,
                "limb_slenderness": s.limb_slenderness,
            }
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FaceParams {
    #[serde(default = "default_eyes_hex", deserialize_with = "deserialize_tolerant_string")]
    pub eye_color: String,
    #[serde(default = "default_one", deserialize_with = "deserialize_tolerant_f32")]
    pub eye_size: f32,
    #[serde(default = "default_eye_tilt", deserialize_with = "deserialize_tolerant_f32")]
    pub eye_tilt_deg: f32,
    #[serde(default = "default_expression", deserialize_with = "deserialize_tolerant_string")]
    pub expression: String,
}

fn default_one() -> f32 {
    1.0
}
fn default_eye_tilt() -> f32 {
    3.0
}
fn default_expression() -> String {
    "calm".to_string()
}

impl Default for FaceParams {
    fn default() -> Self {
        Self {
            eye_color: default_eyes_hex(),
            eye_size: 1.0,
            eye_tilt_deg: 3.0,
            expression: default_expression(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnchoredAttachment {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    pub name: String,
    #[serde(default = "default_anchor", deserialize_with = "deserialize_tolerant_string")]
    pub anchor: String,
    #[serde(default)]
    pub offset_rel: Vec<f32>,
    #[serde(default)]
    pub scale_rel: Vec<f32>,
    #[serde(default)]
    pub rotation_deg: Vec<f32>,
    #[serde(default)]
    pub mirror_x: bool,
    #[serde(default = "default_shape", deserialize_with = "deserialize_tolerant_string")]
    pub shape: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    pub material_group: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    pub color_hex: String,
}

fn default_anchor() -> String {
    "chest".to_string()
}
fn default_shape() -> String {
    "sphere".to_string()
}

impl AnchoredAttachment {
    pub fn to_bridge_value(&self, idx: usize) -> Value {
        let raw_off = [
            *self.offset_rel.first().unwrap_or(&0.0),
            *self.offset_rel.get(1).unwrap_or(&0.0),
            *self.offset_rel.get(2).unwrap_or(&0.0),
        ];
        let (safe_off, _) = clamp_anchor_offset_rel(raw_off);
        let scale = [
            clamp_or(*self.scale_rel.first().unwrap_or(&0.45), 0.08, 4.5, 0.45),
            clamp_or(*self.scale_rel.get(1).unwrap_or(&0.45), 0.08, 4.5, 0.45),
            clamp_or(*self.scale_rel.get(2).unwrap_or(&0.45), 0.08, 4.5, 0.45),
        ];
        let rot = [
            *self.rotation_deg.first().unwrap_or(&0.0),
            *self.rotation_deg.get(1).unwrap_or(&0.0),
            *self.rotation_deg.get(2).unwrap_or(&0.0),
        ];
        let name = if self.name.trim().is_empty() {
            format!("attach_{idx}")
        } else {
            self.name.trim().to_string()
        };
        let mut v = json!({
            "name": name,
            "anchor": self.anchor.trim().to_ascii_lowercase(),
            "offset_rel": safe_off,
            "scale_rel": scale,
            "rotation_deg": rot,
            "mirror_x": self.mirror_x,
            "shape": self.shape.trim().to_ascii_lowercase(),
        });
        if !self.material_group.trim().is_empty() {
            v["material_group"] = json!(self.material_group.trim().to_ascii_lowercase());
        }
        if is_hex_color(&self.color_hex) {
            v["color_hex"] = json!(self.color_hex.trim());
        }
        v
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HairParams {
    #[serde(default = "default_hair_style", deserialize_with = "deserialize_tolerant_string")]
    pub main_style: String,
    #[serde(default = "default_bangs_style", deserialize_with = "deserialize_tolerant_string")]
    pub bangs_style: String,
    #[serde(default = "default_bangs_count")]
    pub bangs_count: usize,
    #[serde(default = "default_bangs_len", deserialize_with = "deserialize_tolerant_f32")]
    pub bangs_length: f32,
    #[serde(default = "default_mount_h", deserialize_with = "deserialize_tolerant_f32")]
    pub mount_height: f32,
    #[serde(default = "default_mount_spread", deserialize_with = "deserialize_tolerant_f32")]
    pub mount_spread: f32,
    #[serde(default = "default_hair_len", deserialize_with = "deserialize_tolerant_f32")]
    pub length: f32,
    #[serde(default = "default_hair_vol", deserialize_with = "deserialize_tolerant_f32")]
    pub volume: f32,
    #[serde(default = "default_hair_taper", deserialize_with = "deserialize_tolerant_f32")]
    pub taper: f32,
    #[serde(default = "default_hair_curl", deserialize_with = "deserialize_tolerant_f32")]
    pub curl: f32,
    #[serde(default = "default_strand_count")]
    pub strand_count: usize,
}

fn default_hair_style() -> String {
    "long_layered_split".to_string()
}
fn default_bangs_style() -> String {
    "center_part".to_string()
}
fn default_bangs_count() -> usize {
    9
}
fn default_bangs_len() -> f32 {
    0.78
}
fn default_mount_h() -> f32 {
    0.36
}
fn default_mount_spread() -> f32 {
    0.92
}
fn default_hair_len() -> f32 {
    3.6
}
fn default_hair_vol() -> f32 {
    1.05
}
fn default_hair_taper() -> f32 {
    0.88
}
fn default_hair_curl() -> f32 {
    0.22
}
fn default_strand_count() -> usize {
    16
}

impl Default for HairParams {
    fn default() -> Self {
        Self {
            main_style: default_hair_style(),
            bangs_style: default_bangs_style(),
            bangs_count: default_bangs_count(),
            bangs_length: default_bangs_len(),
            mount_height: default_mount_h(),
            mount_spread: default_mount_spread(),
            length: default_hair_len(),
            volume: default_hair_vol(),
            taper: default_hair_taper(),
            curl: default_hair_curl(),
            strand_count: default_strand_count(),
        }
    }
}

impl HairParams {
    pub fn canonical_style(&self) -> String {
        let style = self.main_style.trim().to_ascii_lowercase();
        match style.as_str() {
            "twintails" | "ponytail" | "long_layered_split" | "short_bob" | "spiky" => style,
            _ if style.contains("twin") || style.contains("coleta") || style.contains("pigtail") => {
                "twintails".to_string()
            }
            _ if style.contains("pony") => "ponytail".to_string(),
            _ if style.contains("spik") || style.contains("punta") => "spiky".to_string(),
            _ if style.contains("short") || style.contains("bob") || style.contains("corto") => {
                "short_bob".to_string()
            }
            _ => "long_layered_split".to_string(),
        }
    }

    pub fn to_bridge_value(&self) -> Value {
        let bangs_s = self.bangs_style.trim().to_ascii_lowercase();
        let valid_bangs = match bangs_s.as_str() {
            "center_part" | "side_sweep" | "wispy_bangs" => bangs_s,
            _ if bangs_s.contains("side") => "side_sweep".to_string(),
            _ if bangs_s.contains("wisp") => "wispy_bangs".to_string(),
            _ => "center_part".to_string(),
        };
        json!({
            "main_style": self.canonical_style(),
            "bangs_style": valid_bangs,
            "bangs_count": self.bangs_count.clamp(5, 13),
            "bangs_length": clamp_or(self.bangs_length, 0.35, 1.45, 0.78),
            "mount_height": clamp_or(self.mount_height, -0.20, 0.85, 0.36),
            "mount_spread": clamp_or(self.mount_spread, 0.60, 1.12, 0.92),
            "length": clamp_or(self.length, 0.90, 6.80, 3.60),
            "volume": clamp_or(self.volume, 0.55, 1.85, 1.05),
            "taper": clamp_or(self.taper, 0.35, 1.00, 0.88),
            "curl": clamp_or(self.curl, -1.0, 1.0, 0.22),
            "strand_count": self.strand_count.clamp(12, 24),
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterPalette {
    #[serde(default = "default_skin_hex", alias = "skin", deserialize_with = "deserialize_tolerant_string")]
    pub skin_hex: String,
    #[serde(default = "default_hair_hex", alias = "hair", deserialize_with = "deserialize_tolerant_string")]
    pub hair_hex: String,
    #[serde(default = "default_eyes_hex", alias = "eyes", deserialize_with = "deserialize_tolerant_string")]
    pub eyes_hex: String,
    #[serde(default = "default_outfit_hex", alias = "outfit_primary", deserialize_with = "deserialize_tolerant_string")]
    pub outfit_primary_hex: String,
    #[serde(default = "default_outfit_sec_hex", alias = "outfit_secondary", deserialize_with = "deserialize_tolerant_string")]
    pub outfit_secondary_hex: String,
    #[serde(default = "default_accent_hex", alias = "accent", deserialize_with = "deserialize_tolerant_string")]
    pub accent_hex: String,
    #[serde(default = "default_leather_hex", alias = "leather", deserialize_with = "deserialize_tolerant_string")]
    pub leather_hex: String,
    #[serde(default = "default_leggings_hex", alias = "leggings", deserialize_with = "deserialize_tolerant_string")]
    pub leggings_hex: String,
    #[serde(default = "default_boots_hex", alias = "boots", deserialize_with = "deserialize_tolerant_string")]
    pub boots_hex: String,
    #[serde(default = "default_outline_thickness", deserialize_with = "deserialize_tolerant_f32")]
    pub outline_thickness: f32,
}

fn default_skin_hex() -> String {
    "#F4D2C2".to_string()
}
fn default_hair_hex() -> String {
    "#26222A".to_string()
}
fn default_eyes_hex() -> String {
    "#5A8C7A".to_string()
}
fn default_outfit_hex() -> String {
    "#ECEEF4".to_string()
}
fn default_outfit_sec_hex() -> String {
    "#242834".to_string()
}
fn default_accent_hex() -> String {
    "#D4AF37".to_string()
}
fn default_leather_hex() -> String {
    "#262126".to_string()
}
fn default_leggings_hex() -> String {
    "#1E1E26".to_string()
}
fn default_boots_hex() -> String {
    "#4A2E26".to_string()
}
fn default_outline_thickness() -> f32 {
    0.0045
}

impl Default for CharacterPalette {
    fn default() -> Self {
        Self {
            skin_hex: default_skin_hex(),
            hair_hex: default_hair_hex(),
            eyes_hex: default_eyes_hex(),
            outfit_primary_hex: default_outfit_hex(),
            outfit_secondary_hex: default_outfit_sec_hex(),
            accent_hex: default_accent_hex(),
            leather_hex: default_leather_hex(),
            leggings_hex: default_leggings_hex(),
            boots_hex: default_boots_hex(),
            outline_thickness: default_outline_thickness(),
        }
    }
}

impl CharacterPalette {
    pub fn to_style_materials_value(&self, art_style: ArtStyle) -> Value {
        json!({
            "style": art_style.as_str(),
            "palette": {
                "skin": hex_or(&self.skin_hex, &default_skin_hex()),
                "hair": hex_or(&self.hair_hex, &default_hair_hex()),
                "eyes": hex_or(&self.eyes_hex, &default_eyes_hex()),
                "outfit_primary": hex_or(&self.outfit_primary_hex, &default_outfit_hex()),
                "outfit_secondary": hex_or(&self.outfit_secondary_hex, &default_outfit_sec_hex()),
                "accent": hex_or(&self.accent_hex, &default_accent_hex()),
                "leather": hex_or(&self.leather_hex, &default_leather_hex()),
                "leggings": hex_or(&self.leggings_hex, &default_leggings_hex()),
                "boots": hex_or(&self.boots_hex, &default_boots_hex()),
            },
            "outline_thickness": clamp_or(self.outline_thickness, 0.0025, 0.016, 0.0045),
            "outline_color": "#16121E"
        })
    }
}

/// Autonomous, character-agnostic v3.2 Blueprint combining Phase 0 dossier truth
/// with multimodal visual analysis of references (ZERO hardcoded character recipes).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterBlueprint {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    pub character_name: String,
    #[serde(default)]
    pub art_style: ArtStyle,
    #[serde(default)]
    pub body_params: BodyParams,
    #[serde(default)]
    pub face_params: FaceParams,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    pub head_attachments: Vec<AnchoredAttachment>,
    #[serde(default)]
    pub hair_params: HairParams,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    pub outfit_attachments: Vec<AnchoredAttachment>,
    #[serde(default)]
    pub color_palette: CharacterPalette,
}

#[derive(Debug, Deserialize)]
struct LlmQuickLesson {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    notes: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    calls: Vec<BridgeToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseRoundRecord {
    pub round: usize,
    pub verdict: BinaryVerdict,
    pub quality_score: f32,
    pub confidence: f32,
    pub reasoning: String,
    pub param_adjustments: Value,
    pub refinement_applied: bool,
    pub collage_path: Option<String>,
    pub floating_objects: Vec<String>,
    pub calls_executed: Vec<BridgeToolCall>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseBuildReport {
    pub phase_number: usize,
    pub phase_id: String,
    pub phase_title: String,
    pub approved: bool,
    pub final_quality_score: f32,
    pub final_confidence: f32,
    pub floating_count: usize,
    pub rounds: Vec<PhaseRoundRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterProjectDiagnostic {
    pub schema_version: String,
    pub character: String,
    pub art_style: ArtStyle,
    pub completed_at: String,
    pub interrupted_partial: bool,
    pub elapsed_secs: f32,
    pub capture_dir: String,
    pub blend_file: Option<String>,
    pub dossier_file: Option<String>,
    pub reference_images: Vec<String>,
    pub final_captures: Vec<String>,
    pub dossier: Option<CharacterDossier>,
    pub blueprint: CharacterBlueprint,
    pub overall_score: f32,
    pub approved_phases: usize,
    pub total_phases: usize,
    pub floating_objects: Vec<String>,
    pub production_readiness: ProductionReadiness,
    pub phases: Vec<PhaseBuildReport>,
    pub lessons_learned: Vec<String>,
    pub detected_limits: Vec<String>,
}

fn clamp_or(val: f32, lo: f32, hi: f32, fallback: f32) -> f32 {
    if !val.is_finite() || (val == 0.0 && lo > 0.0) {
        fallback
    } else {
        val.clamp(lo, hi)
    }
}

fn is_hex_color(s: &str) -> bool {
    let t = s.trim();
    let hex = t.strip_prefix('#').unwrap_or(t);
    (hex.len() == 6 || hex.len() == 3) && hex.chars().all(|c| c.is_ascii_hexdigit())
}

fn hex_or(s: &str, fallback: &str) -> String {
    if is_hex_color(s) {
        let t = s.trim();
        if t.starts_with('#') {
            t.to_string()
        } else {
            format!("#{t}")
        }
    } else {
        fallback.to_string()
    }
}

fn max_attempts_per_phase() -> usize {
    env::var("DOTO_MAX_ATTEMPTS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 4))
        .unwrap_or(2)
}

/// Truth-priority reconciler: enforces verified Phase 0 dossier facts (official height, art style,
/// canonical hairstyle, pointed ears, verified garment layers & colors) over 4B visual hallucinations.
/// Returns a log of every hallucination automatically corrected.
pub fn reconcile_blueprint_with_dossier(
    bp: &mut CharacterBlueprint,
    dossier: &CharacterDossier,
) -> Vec<String> {
    let mut corrections = Vec::new();

    // 1. Official height truth priority
    if let Some(cm) = dossier.official_height_cm {
        let target_m = (cm / 100.0).clamp(1.15, 2.25);
        if (bp.body_params.total_height - target_m).abs() > 0.03 {
            corrections.push(format!(
                "Altura corregida por dossier: {:.2}m -> {:.2}m ({:.0} cm oficiales)",
                bp.body_params.total_height, target_m, cm
            ));
            bp.body_params.total_height = target_m;
        }
    } else {
        bp.body_params.total_height = dossier.official_height_m;
    }

    // 2. Art style & proportion truth priority
    if bp.art_style != dossier.art_style {
        corrections.push(format!(
            "Estilo corregido por dossier: {} -> {}",
            bp.art_style.as_str(),
            dossier.art_style.as_str()
        ));
        bp.art_style = dossier.art_style;
    }
    bp.body_params.gender = dossier.gender.clone();
    bp.body_params.head_to_body_ratio = dossier.head_to_body_ratio;

    // 3. Canonical hairstyle truth priority (e.g. prevents ponytail hallucination when twintails or long_layered_split is verified!)
    if bp.hair_params.canonical_style() != dossier.hairstyle_canonical {
        corrections.push(format!(
            "Peinado corregido por dossier: '{}' -> '{}'",
            bp.hair_params.main_style, dossier.hairstyle_canonical
        ));
        bp.hair_params.main_style = dossier.hairstyle_canonical.clone();
    }
    if !dossier.bangs_style.trim().is_empty() {
        bp.hair_params.bangs_style = dossier.bangs_style.clone();
    }

    // 4. Verified hair & eye colors
    if let Some(ref h) = dossier.hair_color_hex {
        if is_hex_color(h) {
            bp.color_palette.hair_hex = h.clone();
        }
    }
    if let Some(ref e) = dossier.eye_color_hex {
        if is_hex_color(e) {
            bp.color_palette.eyes_hex = e.clone();
            bp.face_params.eye_color = e.clone();
        }
    }

    // 5. Verified outfit layers & colors
    bp.body_params.outfit_base.upper_style = dossier.outfit.upper_garment.clone();
    bp.body_params.outfit_base.lower_style = dossier.outfit.lower_garment.clone();
    bp.body_params.outfit_base.has_cape = dossier.outfit.has_cape;
    bp.body_params.outfit_base.has_suspenders = dossier.outfit.has_suspenders;
    bp.body_params.outfit_base.has_gloves = dossier.outfit.has_gloves;
    bp.body_params.outfit_base.has_leggings = dossier.outfit.has_leggings;

    for (k, v) in &dossier.outfit.colors {
        if !is_hex_color(v) {
            continue;
        }
        match k.as_str() {
            "outfit_primary" => bp.color_palette.outfit_primary_hex = v.clone(),
            "outfit_secondary" => bp.color_palette.outfit_secondary_hex = v.clone(),
            "boots" => bp.color_palette.boots_hex = v.clone(),
            "accent" => bp.color_palette.accent_hex = v.clone(),
            "leggings" => bp.color_palette.leggings_hex = v.clone(),
            "leather" => bp.color_palette.leather_hex = v.clone(),
            _ => {}
        }
    }

    // 6. Verified pointed ears (if dossier confirms pointed/elf ears and blueprint omitted them)
    if dossier.has_pointed_ears
        && !bp
            .head_attachments
            .iter()
            .any(|a| a.shape.eq_ignore_ascii_case("tapered_ear"))
    {
        bp.head_attachments.push(AnchoredAttachment {
            name: "pointed_ear".to_string(),
            anchor: "ear_left".to_string(),
            offset_rel: vec![0.0, 0.0, 0.0],
            scale_rel: vec![0.92, 0.40, 0.44],
            rotation_deg: vec![0.0, 0.0, -8.0],
            mirror_x: true,
            shape: "tapered_ear".to_string(),
            material_group: "skin".to_string(),
            color_hex: String::new(),
        });
        corrections.push("Orejas puntiagudas anadidas automaticamente desde dossier.".to_string());
    }

    bp.body_params = bp.body_params.sanitized();
    corrections
}

/// Runs the full Doto V.Art.3.2.1 studio 3D character pipeline in Blender 5.3.
pub fn run_character_project(
    req: &FinalExamRequest,
    brain: &Brain,
    eyes: &Eyes,
    bridge: &BlenderBridge,
    kill_switch: &KillSwitch,
    store: &mut KnowledgeStore,
    fetcher: &ResearchFetcher,
) -> Result<CharacterProjectDiagnostic, String> {
    run_character_project_with_refs(req, None, brain, eyes, bridge, kill_switch, store, fetcher)
}

/// Runs the full Doto V.Art.3.2.1 studio 3D character pipeline with:
/// - Phase 0 web dossier + Existence Lock (stops and asks for references if no real evidence exists)
/// - Multi-Reference Director (1 to 10 mapped images prioritized per zone/phase)
/// - Persistent failure-to-fix injection & recording (`knowledge/art_error_memory.json`)
/// - 3 cohesive phases + objective `bmesh` technical metrics + guaranteed `.blend` save.
#[allow(clippy::too_many_arguments)]
pub fn run_character_project_with_refs(
    req: &FinalExamRequest,
    multi_ref_manifest: Option<&MultiRefManifest>,
    brain: &Brain,
    eyes: &Eyes,
    bridge: &BlenderBridge,
    kill_switch: &KillSwitch,
    store: &mut KnowledgeStore,
    fetcher: &ResearchFetcher,
) -> Result<CharacterProjectDiagnostic, String> {
    let started = Instant::now();
    let health = bridge.ping();
    if !health.online {
        return Err(format!(
            "El puente Live IPC de Blender no responde en {}. Lanza Blender con .\\doto_start.cmd -RestartBlender para cargar bridge\\doto_bridge.py.",
            bridge.endpoint()
        ));
    }

    let project_slug = if req.character_slug.trim().is_empty() {
        slugify(&req.character_name)
    } else {
        req.character_slug.clone()
    };
    let capture_dir = PathBuf::from("logs")
        .join("captures")
        .join(format!("project_{project_slug}"));
    let refs_dir = capture_dir.join("refs");
    let _ = fs::create_dir_all(&refs_dir);
    let _ = fs::create_dir_all("output");

    let diag_path = PathBuf::from("knowledge").join(format!("{project_slug}_diagnostic.json"));
    let dossier_path = capture_dir.join("character_dossier.json");
    let ts = Utc::now().format("%Y%m%d_%H%M%S");
    let blend_path = PathBuf::from("output").join(format!("{project_slug}_{ts}.blend"));
    let partial_blend_path =
        PathBuf::from("output").join(format!("{project_slug}_{ts}_partial.blend"));
    let max_attempts = max_attempts_per_phase();

    let mut error_mem = ArtErrorMemory::open_default().unwrap_or_else(|_| {
        ArtErrorMemory::open(PathBuf::from("knowledge").join("art_error_memory.json"))
            .expect("error memory fallback")
    });

    println!();
    println!("==================================================================");
    println!(
        "  DOTO V.Art.3.2.1 ESTUDIO 3D - Modelado Profesional de {}",
        req.character_name
    );
    println!(
        "  Puente IPC : {} (Blender {}) | Max intentos/fase: {} | Memoria fallos: {}",
        bridge.endpoint(),
        health.blender_version.as_deref().unwrap_or("5.3"),
        max_attempts,
        error_mem.doc.lessons.len()
    );
    println!("  Capturas   : {}", capture_dir.display());
    println!("  Archivo    : {}", blend_path.display());
    println!("==================================================================");
    let _ = io::stdout().flush();

    let mut detected_limits: Vec<String> = Vec::new();
    let mut lessons_learned: Vec<String> = Vec::new();

    // =========================================================================
    // FASE 0: Investigacion real + Multi-Referencia (1-10) + Candado de Existencia
    // =========================================================================
    println!(
        "doto> [fase 0/3] investigando ficha real de {} en web/wikis...",
        req.character_name
    );
    let dossier = research_character_dossier(
        &req.character_name,
        &req.prompt,
        Some(brain),
        &capture_dir,
    );
    println!(
        "doto> [fase 0/3] Dossier guardado en {} | altura={:.2}m | estilo={} | peinado={} | fuentes={}",
        dossier_path.display(),
        dossier.official_height_m,
        dossier.art_style.as_str(),
        dossier.hairstyle_canonical,
        dossier.sources.len()
    );

    // Load explicit mapped multi-references (1..=10) if provided; else gather inbox + web refs
    let mut loaded_refs = LoadedMultiRefs::default();
    let mut explicit_user_refs = 0usize;
    let mut inbox_matched_refs = 0usize;
    let mut web_downloaded_refs = 0usize;

    if let Some(manifest) = multi_ref_manifest {
        let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        loaded_refs = manifest.load_images(&cwd)?;
        explicit_user_refs = loaded_refs.len();
        println!(
            "doto> [multi-ref] {} imagen(es) mapeadas cargadas: {}",
            loaded_refs.len(),
            loaded_refs.zone_summary()
        );
    } else {
        println!(
            "doto> [escultor] buscando referencias visuales de {}...",
            req.character_name
        );
        let fetched = fetcher.fetch_character_references(&req.character_name, &refs_dir);
        for (p, img) in fetched {
            let p_str = p.to_string_lossy().to_ascii_lowercase();
            if p_str.contains("study_inbox") {
                inbox_matched_refs += 1;
            } else {
                web_downloaded_refs += 1;
            }
            loaded_refs.entries.push((RefZone::General, p, img));
        }
    }

    // EXISTENCE LOCK: halt BEFORE touching Blender if no real evidence / references exist!
    match verify_character_existence(
        &req.character_name,
        &dossier,
        explicit_user_refs,
        inbox_matched_refs,
        web_downloaded_refs,
    ) {
        ExistenceVerdict::Verified {
            evidence_summary, ..
        } => {
            println!("doto> [existencia] {evidence_summary}");
        }
        ExistenceVerdict::BlockedMissingReferences { user_request, .. } => {
            println!();
            println!("{user_request}");
            println!();
            return Err(user_request);
        }
    }

    let ref_paths = loaded_refs.paths();
    let blueprint_ref_images = loaded_refs.blueprint_images();
    let phase1_ref_b64 = loaded_refs.best_base64_for_phase(1);
    let phase2_ref_b64 = loaded_refs.best_base64_for_phase(2);
    let phase3_ref_b64 = loaded_refs.best_base64_for_phase(3);

    run_targeted_pre_study(brain, store, fetcher, kill_switch);

    // Inject persistent failure->fix lessons from art_error_memory.json into Blueprint planning
    let verified_techniques = summarize_verified_recipes(store);
    let error_lessons_block =
        error_mem.format_lessons_for_prompt(None, Some(dossier.art_style.as_str()), 5);
    if !error_lessons_block.is_empty() {
        println!(
            "doto> [art_error_memory] inyectando {} leccion(es) verificadas para evitar fallos previos.",
            error_mem
                .relevant_lessons(None, Some(dossier.art_style.as_str()), 5)
                .len()
        );
    }
    let combined_techniques = if error_lessons_block.is_empty() {
        verified_techniques
    } else {
        format!("{verified_techniques}\n\n{error_lessons_block}")
    };

    println!(
        "doto> [escultor] sintetizando CharacterBlueprint V.Art.3.2.1 desde dossier + referencias..."
    );
    let mut blueprint = generate_character_blueprint(
        brain,
        &req.character_name,
        &dossier,
        &blueprint_ref_images,
        &combined_techniques,
    );
    let dossier_fixes = reconcile_blueprint_with_dossier(&mut blueprint, &dossier);
    for fix in &dossier_fixes {
        println!("doto> [veracidad] {fix}");
    }
    println!(
        "doto> [escultor] Blueprint final: estilo={} | altura={:.2}m ({:.1} cabezas) | cabello={} | ropa={}/{}",
        blueprint.art_style.as_str(),
        blueprint.body_params.total_height,
        blueprint.body_params.head_to_body_ratio,
        blueprint.hair_params.canonical_style(),
        blueprint.body_params.outfit_base.upper_style,
        blueprint.body_params.outfit_base.lower_style
    );

    // Reset scene ONCE + setup 3-point studio presentation rig
    bridge.reset_scene()?;
    let _ = bridge.setup_studio_presentation(blueprint.art_style.as_str());

    let mut phases: Vec<PhaseBuildReport> = Vec::new();
    let mut phase1_completed = false;
    let mut interrupted_partial = false;
    let style_label = blueprint.art_style.as_str().to_string();

    // =========================================================================
    // FASE 1: Base Mesh Anatomica Real + Rostro Esculpido (Zoom 512x256, zona face/anatomy)
    // =========================================================================
    if !kill_switch.is_triggered() {
        let _ = bridge.checkpoint("phase_1");
        let rep1 = run_phase_loop(
            1,
            "anatomia_y_rostro",
            "Anatomia Base y Rostro (Head Zoom)",
            &style_label,
            true,
            max_attempts,
            &req.character_name,
            phase1_ref_b64,
            &capture_dir,
            "MATERIAL",
            brain,
            eyes,
            bridge,
            kill_switch,
            &mut error_mem,
            &mut blueprint,
            |bp, attempt| {
                if attempt > 1 {
                    let _ = bridge.restore_checkpoint("phase_1");
                }
                let mut calls = Vec::new();
                let mut errs = Vec::new();

                let skip_ears = bp
                    .head_attachments
                    .iter()
                    .any(|a| a.shape.eq_ignore_ascii_case("tapered_ear"));
                let base_p = bp.body_params.to_anatomical_base_value(
                    bp.art_style,
                    &bp.color_palette.eyes_hex,
                    &bp.face_params.expression,
                    skip_ears,
                );
                calls.push(BridgeToolCall {
                    method: "load_or_build_anatomical_base".into(),
                    params: base_p.clone(),
                });
                if let Err(e) = bridge.load_or_build_anatomical_base(base_p) {
                    errs.push(format!("load_or_build_anatomical_base: {e}"));
                }

                for (idx, att) in bp.head_attachments.iter().enumerate() {
                    let ap = att.to_bridge_value(idx);
                    calls.push(BridgeToolCall {
                        method: "attach_part_to_anchor".into(),
                        params: ap.clone(),
                    });
                    if let Err(e) = bridge.attach_part_to_anchor(ap) {
                        errs.push(format!("attach_part_to_anchor({}): {e}", att.name));
                    }
                }

                let mat_p = bp.color_palette.to_style_materials_value(bp.art_style);
                let _ = bridge.apply_style_materials(mat_p);

                let summary_val = json!({
                    "art_style": bp.art_style.as_str(),
                    "body_params": bp.body_params.sanitized(),
                    "eye_color": bp.color_palette.eyes_hex,
                });
                (calls, errs, summary_val)
            },
            |bp, crit| apply_phase_refinement(1, bp, crit),
        );
        phase1_completed = true;
        record_phase_outcome(
            &rep1,
            "topologia_facial",
            &req.character_name,
            store,
            &mut lessons_learned,
            &mut detected_limits,
        );
        phases.push(rep1);
    }

    // =========================================================================
    // FASE 2: Cabello Multicapa 3 Capas (Head Zoom 512x256, zona hair)
    // =========================================================================
    if !kill_switch.is_triggered() {
        let _ = bridge.checkpoint("phase_2");
        let rep2 = run_phase_loop(
            2,
            "cabello_multicapa",
            "Cabello Multicapa 3D (Head Zoom)",
            &style_label,
            true,
            max_attempts,
            &req.character_name,
            phase2_ref_b64,
            &capture_dir,
            "MATERIAL",
            brain,
            eyes,
            bridge,
            kill_switch,
            &mut error_mem,
            &mut blueprint,
            |bp, attempt| {
                if attempt > 1 {
                    let _ = bridge.restore_checkpoint("phase_2");
                }
                let mut calls = Vec::new();
                let mut errs = Vec::new();

                let hair_p = bp.hair_params.to_bridge_value();
                calls.push(BridgeToolCall {
                    method: "create_layered_hair".into(),
                    params: hair_p.clone(),
                });
                if let Err(e) = bridge.create_layered_hair(hair_p.clone()) {
                    errs.push(format!("create_layered_hair: {e}"));
                }

                let mat_p = bp.color_palette.to_style_materials_value(bp.art_style);
                let _ = bridge.apply_style_materials(mat_p);

                (calls, errs, hair_p)
            },
            |bp, crit| apply_phase_refinement(2, bp, crit),
        );
        record_phase_outcome(
            &rep2,
            "curvas_y_cabello",
            &req.character_name,
            store,
            &mut lessons_learned,
            &mut detected_limits,
        );
        phases.push(rep2);
    } else if phase1_completed {
        interrupted_partial = true;
    }

    // =========================================================================
    // FASE 3: Ropa Extraida de la Malla + Sombreado Dual PBR/Toon (768x256, zona outfit/palette)
    // =========================================================================
    if !kill_switch.is_triggered() {
        let _ = bridge.checkpoint("phase_3");
        let rep3 = run_phase_loop(
            3,
            "vestuario_y_sombreado",
            "Vestuario Ajustado, Sombreado e Iluminacion",
            &style_label,
            false,
            max_attempts,
            &req.character_name,
            phase3_ref_b64,
            &capture_dir,
            "MATERIAL",
            brain,
            eyes,
            bridge,
            kill_switch,
            &mut error_mem,
            &mut blueprint,
            |bp, attempt| {
                if attempt > 1 {
                    let _ = bridge.restore_checkpoint("phase_3");
                }
                let mut calls = Vec::new();
                let mut errs = Vec::new();

                let garment_specs = build_garment_plan_from_blueprint(bp);
                for gspec in garment_specs {
                    calls.push(BridgeToolCall {
                        method: "create_fitted_garment".into(),
                        params: gspec.clone(),
                    });
                    if let Err(e) = bridge.create_fitted_garment(gspec) {
                        errs.push(format!("create_fitted_garment: {e}"));
                    }
                }

                for (idx, att) in bp.outfit_attachments.iter().enumerate() {
                    let ap = att.to_bridge_value(100 + idx);
                    calls.push(BridgeToolCall {
                        method: "attach_part_to_anchor".into(),
                        params: ap.clone(),
                    });
                    if let Err(e) = bridge.attach_part_to_anchor(ap) {
                        errs.push(format!("attach_part_to_anchor({}): {e}", att.name));
                    }
                }

                let mat_p = bp.color_palette.to_style_materials_value(bp.art_style);
                calls.push(BridgeToolCall {
                    method: "apply_style_materials".into(),
                    params: mat_p.clone(),
                });
                if let Err(e) = bridge.apply_style_materials(mat_p) {
                    errs.push(format!("apply_style_materials: {e}"));
                }

                let summary_val = json!({
                    "art_style": bp.art_style.as_str(),
                    "outfit_base": bp.body_params.outfit_base,
                    "palette": bp.color_palette,
                });
                (calls, errs, summary_val)
            },
            |bp, crit| apply_phase_refinement(3, bp, crit),
        );
        record_phase_outcome(
            &rep3,
            "toon_shader_ui",
            &req.character_name,
            store,
            &mut lessons_learned,
            &mut detected_limits,
        );
        phases.push(rep3);
    } else if phase1_completed {
        interrupted_partial = true;
    }

    // Objective bmesh production readiness & floating audit
    let final_state = bridge.get_scene_state().unwrap_or_default();
    let floating_objects = find_floating_objects(&final_state, 0.06);
    let production_readiness = evaluate_production_readiness(
        &final_state.technical_metrics,
        &floating_objects,
        blueprint.body_params.total_height,
    );
    if !floating_objects.is_empty() {
        detected_limits.push(format!(
            "Piezas flotantes desconectadas: {:?}",
            floating_objects
        ));
    }

    // Final showcase captures
    let mut final_captures: Vec<String> = Vec::new();
    if !kill_switch.is_triggered() {
        for (view, fname, size) in [
            ("head_closeup", "final_head_closeup", 512),
            ("front", "final_front", 640),
            ("side", "final_side", 640),
            ("back", "final_back", 640),
            ("three_quarter", "final_three_quarter", 640),
        ] {
            let out_file = capture_dir.join(format!("{fname}.jpg"));
            if let Ok(frame) = capture_clean_view(bridge, eyes, &out_file, view, "MATERIAL", size) {
                if let Some(ref p) = frame.saved_path {
                    final_captures.push(p.display().to_string());
                }
            }
        }
        let _ = bridge.set_viewport_camera("three_quarter", None, "MATERIAL", false);
    }

    // Guaranteed `.blend` save on completion OR partial autosave after Ctrl+C once Phase 1 completed
    let target_blend = if interrupted_partial || kill_switch.is_triggered() {
        interrupted_partial = true;
        &partial_blend_path
    } else {
        &blend_path
    };

    let saved_blend = if phase1_completed {
        match bridge.save_blend_allow_after_stop(&target_blend.display().to_string()) {
            Ok(_) => {
                if interrupted_partial {
                    println!(
                        "doto> [autosave] Ctrl+C detectado tras Fase 1: respaldo parcial guardado en {}",
                        target_blend.display()
                    );
                }
                Some(target_blend.display().to_string())
            }
            Err(e) => {
                detected_limits.push(format!("No se pudo guardar archivo .blend: {e}"));
                None
            }
        }
    } else {
        None
    };

    let approved_phases = phases.iter().filter(|p| p.approved).count();
    let overall_score = compute_overall_quality_score(&phases);
    let elapsed_secs = started.elapsed().as_secs_f32();
    let art_style = blueprint.art_style;

    let diagnostic = CharacterProjectDiagnostic {
        schema_version: "V.Art.3.2.1".to_string(),
        character: req.character_name.clone(),
        art_style,
        completed_at: Utc::now().to_rfc3339(),
        interrupted_partial,
        elapsed_secs,
        capture_dir: capture_dir.display().to_string(),
        blend_file: saved_blend.clone(),
        dossier_file: Some(dossier_path.display().to_string()),
        reference_images: ref_paths,
        final_captures,
        dossier: Some(dossier),
        blueprint,
        overall_score,
        approved_phases,
        total_phases: 3,
        floating_objects: floating_objects.clone(),
        production_readiness: production_readiness.clone(),
        phases,
        lessons_learned,
        detected_limits,
    };

    save_project_diagnostic_atomic(&diag_path, &diagnostic)?;

    println!();
    println!("==================================================================");
    println!(
        "  PROYECTO {} - {} [{}] ({}/3 fases SI | calidad {:.2} | {:.1}s)",
        if interrupted_partial {
            "GUARDADO PARCIAL"
        } else {
            "COMPLETADO"
        },
        diagnostic.character,
        art_style.as_str(),
        diagnostic.approved_phases,
        diagnostic.overall_score,
        diagnostic.elapsed_secs
    );
    println!(
        "  Metricas bmesh : {} tris | {} verts | altura {:.2}m (obj {:.2}m) | flotantes: {} | non-manifold: {} | normales inv: {}",
        production_readiness.total_triangles,
        production_readiness.total_vertices,
        production_readiness.actual_height_m,
        production_readiness.target_height_m,
        production_readiness.floating_objects_count,
        production_readiness.non_manifold_edges_count,
        production_readiness.flipped_normals_count
    );
    println!(
        "  Aptitud        : Render/Video={} | Motor Juegos={} | Impresion 3D={}",
        if production_readiness.ready_for_render_video { "OK" } else { "NO" },
        if production_readiness.ready_for_game_engine { "OK" } else { "NO" },
        if production_readiness.ready_for_3d_print { "OK" } else { "NO" },
    );
    println!(
        "  Archivo .blend : {}",
        saved_blend.as_deref().unwrap_or("(no guardado)")
    );
    println!("  Dossier Fase 0 : {}", dossier_path.display());
    println!("  Diagnostico    : {}", diag_path.display());
    println!("==================================================================");
    println!();

    Ok(diagnostic)
}

fn build_garment_plan_from_blueprint(bp: &CharacterBlueprint) -> Vec<Value> {
    let ob = &bp.body_params.outfit_base;
    let mut specs = Vec::new();

    // 1. Upper garment extracted from torso vertex groups
    let upper_type = match ob.upper_style.as_str() {
        "crop_top" => "crop_top",
        "jacket" => "jacket",
        "armor" => "armor",
        "shirt" => "shirt",
        _ => "fitted_top",
    };
    specs.push(json!({
        "name": "garment_upper",
        "garment_type": upper_type,
        "offset": 0.007,
        "thickness": 0.008,
        "material_group": "outfit_primary"
    }));

    // 2. Lower garment (pleated skirt / miniskirt / pants / shorts)
    let lower_type = match ob.lower_style.as_str() {
        "miniskirt" => "miniskirt",
        "pants" => "pants",
        "shorts" => "shorts",
        _ => "pleated_skirt",
    };
    let lower_mat = if lower_type == "pleated_skirt" && ob.has_cape {
        "outfit_primary"
    } else {
        "outfit_secondary"
    };
    specs.push(json!({
        "name": "garment_lower",
        "garment_type": lower_type,
        "flare": ob.skirt_flare,
        "length_rel": if lower_type == "miniskirt" { 0.42 } else { 0.62 },
        "pleat_count": 16,
        "material_group": lower_mat
    }));

    // 3. Optional draped cape / mantle (open-front, never trapping arms!)
    if ob.has_cape || ob.upper_style == "cape_mantle" || ob.upper_style == "cape" {
        specs.push(json!({
            "name": "garment_cape",
            "garment_type": "cape_mantle",
            "length_rel": ob.cape_length,
            "flare": 0.55,
            "material_group": "outfit_secondary"
        }));
        specs.push(json!({
            "name": "garment_collar_trim",
            "garment_type": "belt_collar",
            "material_group": "accent"
        }));
    }

    // 4. Optional suspenders straps
    if ob.has_suspenders {
        specs.push(json!({
            "name": "garment_suspenders",
            "garment_type": "suspenders_straps",
            "material_group": "leather"
        }));
    }

    // 5. Waist belt
    specs.push(json!({
        "name": "garment_waist_belt",
        "garment_type": "belt_collar",
        "material_group": if ob.has_suspenders { "leather" } else { "accent" }
    }));

    // 6. Optional gloves
    if ob.has_gloves {
        specs.push(json!({
            "name": "garment_gloves",
            "garment_type": "gloves",
            "material_group": "leather"
        }));
    }

    // 7. Optional leggings / thigh-high stockings
    if ob.has_leggings {
        specs.push(json!({
            "name": "garment_leggings",
            "garment_type": "leggings",
            "length_rel": 0.85,
            "material_group": "leggings"
        }));
    }

    // 8. Grounded boots
    if ob.has_boots {
        specs.push(json!({
            "name": "garment_boots",
            "garment_type": "boots",
            "length_rel": 0.62,
            "material_group": "boots"
        }));
    }

    specs
}

pub fn compute_overall_quality_score(phases: &[PhaseBuildReport]) -> f32 {
    if phases.is_empty() {
        return 0.0;
    }
    let sum: f32 = phases.iter().map(|p| p.final_quality_score).sum();
    (sum / phases.len() as f32).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn run_phase_loop<S, B, A>(
    phase_number: usize,
    phase_id: &str,
    phase_title: &str,
    style_label: &str,
    use_head_zoom: bool,
    max_attempts: usize,
    character_name: &str,
    reference_b64: Option<&str>,
    capture_dir: &Path,
    shading: &str,
    brain: &Brain,
    eyes: &Eyes,
    bridge: &BlenderBridge,
    kill_switch: &KillSwitch,
    error_mem: &mut ArtErrorMemory,
    state: &mut S,
    mut build_step: B,
    mut apply_refinement: A,
) -> PhaseBuildReport
where
    B: FnMut(&S, usize) -> (Vec<BridgeToolCall>, Vec<String>, Value),
    A: FnMut(&mut S, &PhaseBinaryCritique) -> bool,
{
    let mut rounds = Vec::new();
    let mut approved = false;
    let mut final_quality = 0.0f32;
    let mut final_confidence = 0.0f32;
    let mut last_floating_count = 0usize;
    let mut prev_fail: Option<(Value, f32, String)> = None;

    for attempt in 1..=max_attempts.max(1) {
        if kill_switch.is_triggered() {
            break;
        }
        let (calls, mut errors, params_val) = build_step(state, attempt);
        let params_json = params_val.to_string();

        let floating = bridge
            .get_scene_state()
            .map(|s| find_floating_objects(&s, 0.06))
            .unwrap_or_default();
        last_floating_count = floating.len();

        let (critique, saved_collage) = if use_head_zoom {
            // Phase 1 & Phase 2: crisp 512x512 head_closeup -> 512x256 head-zoom collage!
            let head_path = capture_dir.join(format!("phase_{phase_number:02}_r{attempt}_head.jpg"));
            let collage_path =
                capture_dir.join(format!("phase_{phase_number:02}_r{attempt}_head_zoom.jpg"));
            match capture_clean_view(bridge, eyes, &head_path, "head_closeup", shading, 512) {
                Ok(h_frame) => match build_head_zoom_collage(
                    reference_b64,
                    &h_frame,
                    Some(collage_path.clone()),
                ) {
                    Ok(collage) => (
                        eyes.evaluate_phase_collage(
                            brain,
                            character_name,
                            phase_number,
                            phase_title,
                            &collage,
                            &params_json,
                            &floating,
                        ),
                        Some(collage_path.display().to_string()),
                    ),
                    Err(e) => {
                        errors.push(format!("Head-zoom collage fallo: {e}"));
                        (fallback_no_critique(&e), None)
                    }
                },
                Err(e) => {
                    errors.push(format!("Captura head_closeup fallo: {e}"));
                    (fallback_no_critique(&e), None)
                }
            }
        } else {
            // Phase 3: full body 768x256 collage [Reference | Front | 3/4]
            let front_path = capture_dir.join(format!("phase_{phase_number:02}_r{attempt}_front.jpg"));
            let tq_path = capture_dir.join(format!("phase_{phase_number:02}_r{attempt}_3q.jpg"));
            let collage_path =
                capture_dir.join(format!("phase_{phase_number:02}_r{attempt}_collage.jpg"));
            let f_cap = capture_clean_view(bridge, eyes, &front_path, "front", shading, 512);
            let t_cap = capture_clean_view(bridge, eyes, &tq_path, "three_quarter", shading, 512);
            match (f_cap, t_cap) {
                (Ok(f_frame), Ok(t_frame)) => match build_comparison_collage(
                    reference_b64,
                    &f_frame,
                    &t_frame,
                    Some(collage_path.clone()),
                ) {
                    Ok(collage) => (
                        eyes.evaluate_phase_collage(
                            brain,
                            character_name,
                            phase_number,
                            phase_title,
                            &collage,
                            &params_json,
                            &floating,
                        ),
                        Some(collage_path.display().to_string()),
                    ),
                    Err(e) => {
                        errors.push(format!("Collage 768x256 fallo: {e}"));
                        (fallback_no_critique(&e), None)
                    }
                },
                (Err(e), _) | (_, Err(e)) => {
                    errors.push(format!("Captura cuerpo completo fallo: {e}"));
                    (fallback_no_critique(&e), None)
                }
            }
        };

        final_quality = critique.quality_score;
        final_confidence = critique.confidence;

        // Persistent Failure-to-Fix Memory: if previous attempt was NO and this attempt achieved SI
        // or gained >= 0.15 quality score, persist the verified correction to knowledge/art_error_memory.json!
        if let Some((before_params, before_score, before_symptom)) = prev_fail.take() {
            if let Ok(Some(_lesson)) = error_mem.record_if_improved(
                phase_id,
                style_label,
                &before_symptom,
                &before_params,
                &params_val,
                BinaryVerdict::No,
                before_score,
                critique.verdict,
                critique.quality_score,
            ) {
                println!(
                    "doto> [art_error_memory] leccion guardada en knowledge/art_error_memory.json ({:.2} -> {:.2})",
                    before_score, critique.quality_score
                );
            }
        }

        let mut refinement_applied = false;
        if critique.verdict == BinaryVerdict::Si {
            approved = true;
            println!(
                "doto> [fase {phase_number}/3: {phase_id}] pensando: \"vamos a ver si quedo bien...\" -> SI (calidad {:.2} | conf {:.2}): {} -> pasando a siguiente fase.",
                critique.quality_score, critique.confidence, critique.reasoning
            );
        } else {
            if attempt < max_attempts {
                prev_fail = Some((
                    params_val.clone(),
                    critique.quality_score,
                    critique.reasoning.clone(),
                ));
                refinement_applied = apply_refinement(state, &critique);
            }
            let next_txt = if attempt >= max_attempts {
                format!("limite de {max_attempts} intentos alcanzado -> continuando")
            } else {
                format!(
                    "aplicando refinamiento real (intento {}/{max_attempts})...",
                    attempt + 1
                )
            };
            println!(
                "doto> [fase {phase_number}/3: {phase_id}] pensando: \"vamos a ver si quedo bien...\" -> NO (calidad {:.2} | conf {:.2}): {} -> {next_txt}",
                critique.quality_score, critique.confidence, critique.reasoning
            );
        }
        let _ = io::stdout().flush();

        rounds.push(PhaseRoundRecord {
            round: attempt,
            verdict: critique.verdict,
            quality_score: critique.quality_score,
            confidence: critique.confidence,
            reasoning: critique.reasoning.clone(),
            param_adjustments: critique.param_adjustments.clone(),
            refinement_applied,
            collage_path: saved_collage,
            floating_objects: floating,
            calls_executed: calls,
            errors,
        });

        if approved {
            break;
        }
    }

    PhaseBuildReport {
        phase_number,
        phase_id: phase_id.to_string(),
        phase_title: phase_title.to_string(),
        approved,
        final_quality_score: final_quality,
        final_confidence,
        floating_count: last_floating_count,
        rounds,
    }
}

fn fallback_no_critique(err: &str) -> PhaseBinaryCritique {
    PhaseBinaryCritique {
        verdict: BinaryVerdict::No,
        quality_score: enforce_binary_verdict_invariant(BinaryVerdict::No, 0.35),
        confidence: 0.50,
        reasoning: format!("Evaluacion incompleta ({err}); refinando."),
        param_adjustments: json!({}),
    }
}

fn capture_clean_view(
    bridge: &BlenderBridge,
    _eyes: &Eyes,
    out_file: &Path,
    view: &str,
    shading: &str,
    size: u32,
) -> Result<crate::eyes::CapturedFrame, String> {
    bridge
        .capture_viewport_to_file(out_file, view, None, shading, true, size, size)
        .or_else(|_| {
            let _ = bridge.set_viewport_camera(view, None, shading, true);
            thread::sleep(Duration::from_millis(240));
            capture_blender_frame(size, view, out_file.parent())
        })
}

fn record_phase_outcome(
    report: &PhaseBuildReport,
    topic_id: &str,
    character_name: &str,
    store: &mut KnowledgeStore,
    lessons_learned: &mut Vec<String>,
    detected_limits: &mut Vec<String>,
) {
    if report.approved {
        lessons_learned.push(format!(
            "Fase {} '{}' de {} aprobada (SI, calidad {:.2}) en {} intento(s)",
            report.phase_number,
            report.phase_title,
            character_name,
            report.final_quality_score,
            report.rounds.len()
        ));
        if let Some(last) = report.rounds.last() {
            let _ = store.record_project_lesson(
                topic_id,
                &format!("{} ({})", report.phase_title, character_name),
                &last.reasoning,
                last.calls_executed.clone(),
            );
        }
    } else {
        detected_limits.push(format!(
            "Fase {} '{}' no alcanzo aprobacion SI tras {} intento(s) (calidad final {:.2}).",
            report.phase_number,
            report.phase_title,
            report.rounds.len(),
            report.final_quality_score
        ));
    }
}

/// Propagates `param_adjustments` (and deterministic reasoning-based fallback if the LLM omitted
/// explicit fields) so attempt 2/2 after a `NO` verdict ALWAYS mutates parameters meaningfully.
pub fn apply_phase_refinement(
    phase_number: usize,
    bp: &mut CharacterBlueprint,
    critique: &PhaseBinaryCritique,
) -> bool {
    let before = serde_json::to_string(bp).unwrap_or_default();
    let adj = &critique.param_adjustments;
    let reason = normalize_spanish(&critique.reasoning);

    match phase_number {
        1 => {
            apply_phase1_adjustments(bp, adj);
            if serde_json::to_string(bp).unwrap_or_default() == before {
                if reason.contains("mandibula") || reason.contains("menton") || reason.contains("triangular") {
                    bp.body_params.jaw_width = (bp.body_params.jaw_width + 0.08).clamp(0.75, 1.15);
                    bp.body_params.chin_sharpness = (bp.body_params.chin_sharpness - 0.15).clamp(0.15, 0.85);
                } else if reason.contains("hombro") || reason.contains("ancho") {
                    bp.body_params.shoulder_width = (bp.body_params.shoulder_width * 0.94).clamp(1.10, 2.10);
                } else {
                    bp.body_params.jaw_width = (bp.body_params.jaw_width + 0.05).clamp(0.75, 1.15);
                    bp.body_params.waist_ratio = (bp.body_params.waist_ratio - 0.03).clamp(0.52, 0.98);
                }
            }
        }
        2 => {
            apply_phase2_adjustments(&mut bp.hair_params, adj);
            if serde_json::to_string(bp).unwrap_or_default() == before {
                if reason.contains("corto") || reason.contains("largo") {
                    bp.hair_params.length = (bp.hair_params.length + 0.75).clamp(1.2, 6.2);
                } else if reason.contains("volumen") || reason.contains("delgado") || reason.contains("plano") {
                    bp.hair_params.volume = (bp.hair_params.volume + 0.18).clamp(0.65, 1.75);
                    bp.hair_params.strand_count = (bp.hair_params.strand_count + 2).clamp(12, 24);
                } else if reason.contains("flequillo") || reason.contains("ojos") {
                    bp.hair_params.bangs_length = (bp.hair_params.bangs_length - 0.10).clamp(0.45, 1.30);
                } else {
                    bp.hair_params.volume = (bp.hair_params.volume + 0.12).clamp(0.65, 1.75);
                    bp.hair_params.strand_count = (bp.hair_params.strand_count + 2).clamp(12, 24);
                }
            }
        }
        _ => {
            apply_phase3_adjustments(bp, adj);
            if serde_json::to_string(bp).unwrap_or_default() == before {
                if reason.contains("falda") || reason.contains("vuelo") {
                    bp.body_params.outfit_base.skirt_flare =
                        (bp.body_params.outfit_base.skirt_flare + 0.14).clamp(0.15, 0.95);
                } else if reason.contains("capa") {
                    bp.body_params.outfit_base.cape_length =
                        (bp.body_params.outfit_base.cape_length + 0.15).clamp(0.20, 0.95);
                } else {
                    bp.body_params.outfit_base.skirt_flare =
                        (bp.body_params.outfit_base.skirt_flare + 0.10).clamp(0.15, 0.95);
                    bp.color_palette.outline_thickness =
                        (bp.color_palette.outline_thickness * 0.85).clamp(0.0025, 0.014);
                }
            }
        }
    }

    serde_json::to_string(bp).unwrap_or_default() != before
}

fn apply_phase1_adjustments(bp: &mut CharacterBlueprint, adj: &Value) {
    let Some(obj) = adj.as_object() else { return };
    if let Some(v) = num_field(obj, "total_height") {
        bp.body_params.total_height = v.clamp(1.15, 2.25);
    }
    if let Some(v) = num_field(obj, "head_to_body_ratio") {
        bp.body_params.head_to_body_ratio = v.clamp(4.8, 8.2);
    }
    if let Some(v) = num_field(obj, "chin_sharpness") {
        bp.body_params.chin_sharpness = v.clamp(0.0, 1.0);
    }
    if let Some(v) = num_field(obj, "jaw_width") {
        bp.body_params.jaw_width = v.clamp(0.65, 1.20);
    }
    if let Some(v) = num_field(obj, "shoulder_width") {
        bp.body_params.shoulder_width = v.clamp(1.05, 2.25);
    }
    if let Some(v) = num_field(obj, "waist_ratio") {
        bp.body_params.waist_ratio = v.clamp(0.48, 1.05);
    }
    if let Some(v) = num_field(obj, "hip_ratio") {
        bp.body_params.hip_ratio = v.clamp(0.70, 1.32);
    }
    if let Some(v) = num_field(obj, "limb_slenderness") {
        bp.body_params.limb_slenderness = v.clamp(0.62, 1.35);
    }
    if let Some(s) = obj.get("eye_color").and_then(Value::as_str) {
        if is_hex_color(s) {
            bp.color_palette.eyes_hex = s.trim().to_string();
            bp.face_params.eye_color = s.trim().to_string();
        }
    }
}

fn apply_phase2_adjustments(hair: &mut HairParams, adj: &Value) {
    let Some(obj) = adj.as_object() else { return };
    if let Some(s) = obj.get("main_style").and_then(Value::as_str) {
        if !s.trim().is_empty() {
            hair.main_style = s.trim().to_string();
        }
    }
    if let Some(s) = obj.get("bangs_style").and_then(Value::as_str) {
        if !s.trim().is_empty() {
            hair.bangs_style = s.trim().to_string();
        }
    }
    if let Some(v) = num_field(obj, "mount_height") {
        hair.mount_height = v.clamp(-0.20, 0.85);
    }
    if let Some(v) = num_field(obj, "mount_spread") {
        hair.mount_spread = v.clamp(0.60, 1.12);
    }
    if let Some(v) = num_field(obj, "length") {
        hair.length = v.clamp(0.90, 6.80);
    }
    if let Some(v) = num_field(obj, "volume") {
        hair.volume = v.clamp(0.55, 1.85);
    }
    if let Some(v) = num_field(obj, "taper") {
        hair.taper = v.clamp(0.35, 1.00);
    }
    if let Some(v) = num_field(obj, "curl") {
        hair.curl = v.clamp(-1.0, 1.0);
    }
    if let Some(v) = num_field(obj, "strand_count") {
        hair.strand_count = (v.round() as usize).clamp(12, 24);
    }
    if let Some(v) = num_field(obj, "bangs_length") {
        hair.bangs_length = v.clamp(0.35, 1.45);
    }
    if let Some(v) = num_field(obj, "bangs_count") {
        hair.bangs_count = (v.round() as usize).clamp(5, 13);
    }
}

fn apply_phase3_adjustments(bp: &mut CharacterBlueprint, adj: &Value) {
    let Some(obj) = adj.as_object() else { return };
    if let Some(s) = obj.get("style").and_then(Value::as_str) {
        bp.art_style = ArtStyle::from_str_tolerant(s);
    }
    if let Some(v) = num_field(obj, "skirt_flare") {
        bp.body_params.outfit_base.skirt_flare = v.clamp(0.10, 1.0);
    }
    if let Some(v) = num_field(obj, "cape_length") {
        bp.body_params.outfit_base.cape_length = v.clamp(0.15, 1.0);
    }
    if let Some(v) = num_field(obj, "outline_thickness") {
        bp.color_palette.outline_thickness = v.clamp(0.0025, 0.016);
    }
    let pal = &mut bp.color_palette;
    for (keys, field) in [
        (["skin", "skin_hex"], &mut pal.skin_hex),
        (["hair", "hair_hex"], &mut pal.hair_hex),
        (["eyes", "eyes_hex"], &mut pal.eyes_hex),
        (["outfit_primary", "outfit_primary_hex"], &mut pal.outfit_primary_hex),
        (["outfit_secondary", "outfit_secondary_hex"], &mut pal.outfit_secondary_hex),
        (["accent", "accent_hex"], &mut pal.accent_hex),
        (["leather", "leather_hex"], &mut pal.leather_hex),
        (["leggings", "leggings_hex"], &mut pal.leggings_hex),
        (["boots", "boots_hex"], &mut pal.boots_hex),
    ] {
        for k in keys {
            if let Some(s) = obj.get(k).and_then(Value::as_str) {
                if is_hex_color(s) {
                    *field = s.trim().to_string();
                }
            }
        }
    }
}

fn num_field(obj: &serde_json::Map<String, Value>, key: &str) -> Option<f32> {
    let val = obj.get(key)?;
    if let Some(f) = val.as_f64() {
        return Some(f as f32);
    }
    val.as_str().and_then(|s| s.trim().parse::<f32>().ok())
}

fn run_targeted_pre_study(
    brain: &Brain,
    store: &mut KnowledgeStore,
    fetcher: &ResearchFetcher,
    kill_switch: &KillSwitch,
) {
    let priority_topics = [
        (
            "curvas_y_cabello",
            "anime hair bezier bevel taper",
            "https://docs.blender.org/manual/en/latest/modeling/curves/properties/geometry.html",
        ),
        (
            "toon_shader_ui",
            "principled bsdf cel shader solidify",
            "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/solidify.html",
        ),
    ];

    let mut studied = 0usize;
    for (topic_id, subtopic, seed_url) in priority_topics {
        if studied >= 1 || kill_switch.is_triggered() {
            break;
        }
        let mastery = store
            .doc
            .topics
            .get(topic_id)
            .map(|t| t.mastery_pct)
            .unwrap_or(0.0);
        if mastery >= 40.0 {
            continue;
        }
        if let Ok(mat) = fetcher.fetch_web_or_article(
            topic_id,
            &[seed_url.to_string()],
            &[format!("blender {subtopic}")],
            subtopic,
            false,
            store,
        ) {
            let sys = format!(
                "Resume en JSON compacto 1 tecnica clave de Blender 5.3 (cero codigo Python).\n{BRIDGE_TOOLS_PROMPT}"
            );
            let usr = format!(
                "Fuente: {}\nTexto:\n{}\nDevuelve: {{\"notes\":\"resumen breve\",\"calls\":[]}}",
                mat.title, mat.text
            );
            if let Ok(resp) = brain.chat_json::<LlmQuickLesson>(&sys, &usr, &[], 420) {
                let _ = store.record_project_lesson(topic_id, subtopic, &resp.notes, resp.calls);
                studied += 1;
            }
        }
    }
}

fn summarize_verified_recipes(store: &KnowledgeStore) -> String {
    let mut lines = Vec::new();
    for topic in store.doc.topics.values() {
        for c in topic
            .cards
            .iter()
            .filter(|c| c.verified_in_blender || !c.verified_recipe.is_empty())
            .rev()
            .take(1)
        {
            lines.push(format!(
                "- [{}] {}: {}",
                topic.id,
                c.subtopic,
                c.conceptual_reasoning.chars().take(100).collect::<String>()
            ));
        }
    }
    if lines.is_empty() {
        "Aplicar base anatomica organica, ropa ajustada por capas, cabello multicapa y sombreado de estudio."
            .to_string()
    } else {
        lines.into_iter().take(5).collect::<Vec<_>>().join("\n")
    }
}

/// Generates a complete v3.2 `CharacterBlueprint` from Phase 0 dossier + visual reference.
pub fn generate_character_blueprint(
    brain: &Brain,
    character_name: &str,
    dossier: &CharacterDossier,
    ref_images: &[ImageInput],
    verified_techniques: &str,
) -> CharacterBlueprint {
    let dossier_block = format_dossier_for_prompt(dossier);
    let system_prompt = "Eres el director artistico 3D de Doto v3.2. Recibes una FICHA VERIFICADA (Fase 0) y la referencia visual del personaje.\n\
         Respeta SIEMPRE los datos verificados de la ficha (altura, estilo 'semi_realistic_pbr'|'stylized_anime', peinado canonico y vestuario por capas) y completa los colores #HEX y proporciones finas desde la referencia.\n\
         Opciones validas:\n\
         - art_style: \"semi_realistic_pbr\" | \"stylized_anime\"\n\
         - upper_style: \"crop_top\" | \"fitted_top\" | \"shirt\" | \"cape_mantle\" | \"jacket\" | \"armor\"\n\
         - lower_style: \"pleated_skirt\" | \"miniskirt\" | \"pants\" | \"shorts\"\n\
         - hair main_style: \"long_layered_split\" | \"twintails\" | \"ponytail\" | \"short_bob\" | \"spiky\"\n\
         - bangs_style: \"center_part\" | \"side_sweep\" | \"wispy_bangs\"\n\
         PROHIBIDO codigo Python. Responde SOLO con JSON compacto valido.";

    let user_prompt = format!(
        "{dossier_block}\n\n\
         Tecnicas verificadas:\n{verified_techniques}\n\n\
         Devuelve EXACTAMENTE este JSON compacto:\n\
         {{\"character_name\":\"{character_name}\",\"art_style\":\"{}\",\"body_params\":{{\"gender\":\"{}\",\"total_height\":{:.2},\"head_to_body_ratio\":{:.1},\"chin_sharpness\":0.42,\"jaw_width\":0.90,\"shoulder_width\":1.52,\"waist_ratio\":0.65,\"hip_ratio\":0.98,\"limb_slenderness\":0.90,\"outfit_base\":{{\"upper_style\":\"{}\",\"lower_style\":\"{}\",\"has_boots\":true,\"has_cape\":{},\"has_suspenders\":{},\"has_gloves\":{},\"has_leggings\":{},\"cape_length\":0.48,\"skirt_flare\":0.55}}}},\"face_params\":{{\"eye_color\":\"#HEX\",\"eye_size\":1.0,\"eye_tilt_deg\":3.0,\"expression\":\"calm\"}},\"head_attachments\":[],\"hair_params\":{{\"main_style\":\"{}\",\"bangs_style\":\"{}\",\"bangs_count\":9,\"bangs_length\":0.78,\"mount_height\":0.36,\"mount_spread\":0.92,\"length\":3.8,\"volume\":1.05,\"taper\":0.88,\"curl\":0.22,\"strand_count\":16}},\"outfit_attachments\":[],\"color_palette\":{{\"skin_hex\":\"#F4D2C2\",\"hair_hex\":\"#HEX\",\"eyes_hex\":\"#HEX\",\"outfit_primary_hex\":\"#HEX\",\"outfit_secondary_hex\":\"#HEX\",\"accent_hex\":\"#HEX\",\"leather_hex\":\"#262126\",\"leggings_hex\":\"#1E1E26\",\"boots_hex\":\"#HEX\",\"outline_thickness\":0.0045}}}}",
        dossier.art_style.as_str(),
        dossier.gender,
        dossier.official_height_m,
        dossier.head_to_body_ratio,
        dossier.outfit.upper_garment,
        dossier.outfit.lower_garment,
        dossier.outfit.has_cape,
        dossier.outfit.has_suspenders,
        dossier.outfit.has_gloves,
        dossier.outfit.has_leggings,
        dossier.hairstyle_canonical,
        dossier.bangs_style
    );

    let imgs: Vec<ImageInput> = ref_images.iter().take(1).cloned().collect();
    match brain.chat_json::<CharacterBlueprint>(system_prompt, &user_prompt, &imgs, 1250) {
        Ok(mut bp) => {
            if bp.character_name.trim().is_empty() {
                bp.character_name = character_name.to_string();
            }
            bp
        }
        Err(_) => generic_character_agnostic_blueprint(character_name),
    }
}

pub fn generic_character_agnostic_blueprint(character_name: &str) -> CharacterBlueprint {
    CharacterBlueprint {
        character_name: character_name.to_string(),
        art_style: ArtStyle::StylizedAnime,
        body_params: BodyParams::default(),
        face_params: FaceParams::default(),
        head_attachments: Vec::new(),
        hair_params: HairParams::default(),
        outfit_attachments: Vec::new(),
        color_palette: CharacterPalette::default(),
    }
}

pub fn save_project_diagnostic_atomic(
    path: &Path,
    diagnostic: &CharacterProjectDiagnostic,
) -> Result<(), String> {
    let val = serde_json::to_value(diagnostic)
        .map_err(|e| format!("Error serializando diagnostico de proyecto: {e}"))?;
    check_json_no_python(&val)
        .map_err(|v| format!("Guardrail bloqueo diagnostico de proyecto por Python: {v}"))?;
    write_json_atomic(path, diagnostic)
}

/// Mandatory v3.2 live Blender 5.3 dual-engine smoke test (`--smoke-v32`):
/// builds a complete **`semi_realistic_pbr`** martial-artist archetype using 3-point studio lighting,
/// organic anatomical Base Mesh (nose, 3D lips, recessed eye sockets, 3D eyeballs/eyelids),
/// body-extracted tailored garments (`crop_top`, `miniskirt`, `suspenders_straps`, `gloves`, `leggings`, `boots`),
/// 3-layer flowing hair (`long_layered_split`, 18 strands + wispy bangs), and real Principled BSDF PBR
/// materials (ZERO cartoon outline!). Verifies 0 floating pieces and saves:
///   - `logs/captures/smoke_v32_face.jpg` (512x512 close-up)
///   - `logs/captures/smoke_v32_full.jpg` (640x640 full-body 3/4 showcase)
pub fn run_v32_smoke_test(eyes: &Eyes, bridge: &BlenderBridge) -> Result<(PathBuf, PathBuf), String> {
    let started = Instant::now();
    let health = bridge.ping();
    if !health.online {
        return Err(format!(
            "Puente IPC no conectado en {}. Abre Blender con --python bridge\\doto_bridge.py.",
            bridge.endpoint()
        ));
    }

    println!(
        "[smoke-v32] Conectado a Blender {} via IPC ({})",
        health.blender_version.as_deref().unwrap_or("5.3"),
        bridge.endpoint()
    );
    bridge.reset_scene()?;

    // 1. 3-Point Studio Presentation Lighting for semi_realistic_pbr
    bridge.setup_studio_presentation("semi_realistic_pbr")?;
    println!("[smoke-v32] 1/5 setup_studio_presentation (semi_realistic_pbr) OK");

    // 2. Organic Anatomical Base Mesh (1.67m, 7.2 heads, sculpted face/nose/lips/sockets/eyeballs)
    let base_res = bridge.load_or_build_anatomical_base(json!({
        "gender": "female",
        "style": "semi_realistic_pbr",
        "total_height": 1.67,
        "eye_color": "#A8242C",
        "expression": "calm",
        "skip_default_ears": false,
        "proportions": {
            "head_to_body_ratio": 7.2,
            "chin_sharpness": 0.35,
            "jaw_width": 0.92,
            "shoulder_width": 1.56,
            "waist_ratio": 0.62,
            "hip_ratio": 0.98,
            "limb_slenderness": 0.92
        }
    }))?;
    println!(
        "[smoke-v32] 2/5 load_or_build_anatomical_base OK (source={}, objetos={})",
        base_res["source"].as_str().unwrap_or("procedural"),
        base_res["created_objects"]
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0)
    );

    // 3. Body-extracted tailored garments (NO rigid cylinders trapping arms!)
    for spec in [
        json!({"name": "smoke_crop_top", "garment_type": "crop_top", "offset": 0.007, "thickness": 0.007, "material_group": "outfit_primary"}),
        json!({"name": "smoke_miniskirt", "garment_type": "miniskirt", "flare": 0.52, "length_rel": 0.42, "pleat_count": 16, "material_group": "outfit_secondary"}),
        json!({"name": "smoke_suspenders", "garment_type": "suspenders_straps", "material_group": "leather"}),
        json!({"name": "smoke_belt", "garment_type": "belt_collar", "material_group": "leather"}),
        json!({"name": "smoke_gloves", "garment_type": "gloves", "material_group": "leather"}),
        json!({"name": "smoke_leggings", "garment_type": "leggings", "length_rel": 0.85, "material_group": "leggings"}),
        json!({"name": "smoke_boots", "garment_type": "boots", "length_rel": 0.58, "material_group": "boots"}),
    ] {
        bridge.create_fitted_garment(spec)?;
    }
    println!("[smoke-v32] 3/5 create_fitted_garment (7 prendas ajustadas) OK");

    // 4. 3-Layer Flowing Studio Hair (22 fine matte strands + 11 forehead-hugging bangs & cheek locks)
    let hair_res = bridge.create_layered_hair(json!({
        "main_style": "long_layered_split",
        "bangs_style": "center_part",
        "bangs_count": 11,
        "bangs_length": 0.78,
        "length": 4.8,
        "volume": 1.0,
        "taper": 0.92,
        "curl": 0.18,
        "strand_count": 22
    }))?;
    println!(
        "[smoke-v32] 4/5 create_layered_hair OK ({} piezas, roots_embedded={})",
        hair_res["strand_count"].as_u64().unwrap_or(0),
        hair_res["all_roots_embedded"].as_bool().unwrap_or(false)
    );

    // 5. Real Principled BSDF semi_realistic_pbr materials (ZERO cartoon outline!)
    let mat_res = bridge.apply_style_materials(json!({
        "style": "semi_realistic_pbr",
        "palette": {
            "skin": "#F2CFC0",
            "hair": "#1C181E",
            "eyes": "#A8242C",
            "outfit_primary": "#F2F3F7",
            "outfit_secondary": "#1E2028",
            "accent": "#C8A448",
            "leather": "#241E22",
            "leggings": "#18181E",
            "boots": "#8C2228"
        }
    }))?;
    println!(
        "[smoke-v32] 5/5 apply_style_materials OK (assigned={}, outlined={})",
        mat_res["assigned_count"].as_u64().unwrap_or(0),
        mat_res["outlined_count"].as_u64().unwrap_or(0)
    );

    // Audit objective technical metrics & connectivity
    let state = bridge.get_scene_state()?;
    let floating = find_floating_objects(&state, 0.06);
    let readiness = evaluate_production_readiness(&state.technical_metrics, &floating, 1.67);
    println!(
        "[smoke-v32] Metricas bmesh: {} tris | {} verts | altura {:.2}m (obj 1.67m) | flotantes: {} {:?} | non-manifold: {} | normales inv: {}",
        readiness.total_triangles,
        readiness.total_vertices,
        readiness.actual_height_m,
        readiness.floating_objects_count,
        floating,
        readiness.non_manifold_edges_count,
        readiness.flipped_normals_count
    );
    if !floating.is_empty() {
        return Err(format!(
            "Smoke v3.2 fallo anti-flotacion: piezas desconectadas = {:?}",
            floating
        ));
    }

    // Save mandatory face close-up & full-body showcase renders
    let cap_dir = PathBuf::from("logs").join("captures");
    let _ = fs::create_dir_all(&cap_dir);
    let face_path = cap_dir.join("smoke_v32_face.jpg");
    let full_path = cap_dir.join("smoke_v32_full.jpg");

    capture_clean_view(bridge, eyes, &face_path, "head_closeup", "MATERIAL", 512)?;
    capture_clean_view(bridge, eyes, &full_path, "three_quarter", "MATERIAL", 640)?;

    let _ = bridge.set_viewport_camera("three_quarter", None, "MATERIAL", false);

    println!(
        "[smoke-v32] OK en {:.2}s | face={} | full={} | Render={} Game={} Print3D={}",
        started.elapsed().as_secs_f32(),
        face_path.display(),
        full_path.display(),
        readiness.ready_for_render_video,
        readiness.ready_for_game_engine,
        readiness.ready_for_3d_print
    );
    Ok((face_path, full_path))
}

/// v3.1 compatible stylized anime smoke test (`--smoke-v31`).
pub fn run_v31_smoke_test(eyes: &Eyes, bridge: &BlenderBridge) -> Result<PathBuf, String> {
    let started = Instant::now();
    let health = bridge.ping();
    if !health.online {
        return Err(format!(
            "Puente IPC no conectado en {}. Abre Blender con --python bridge\\doto_bridge.py.",
            bridge.endpoint()
        ));
    }
    bridge.reset_scene()?;
    bridge.build_parametric_body(json!({
        "style": "stylized_anime",
        "total_height": 1.60,
        "head_to_body_ratio": 5.9,
        "eye_color": "#4A9E86",
        "skip_default_ears": true,
        "outfit_base": { "upper_style": "cape", "lower_style": "skirt", "has_boots": true, "cape_length": 0.42, "skirt_flare": 0.58 }
    }))?;
    bridge.attach_part_to_anchor(json!({
        "name": "smoke_pointed_ear",
        "anchor": "ear_left",
        "offset_rel": [0.0, 0.0, 0.0],
        "scale_rel": [0.95, 0.42, 0.46],
        "rotation_deg": [0.0, 0.0, -8.0],
        "mirror_x": true,
        "shape": "tapered_ear",
        "material_group": "skin"
    }))?;
    bridge.create_anchored_hair_group(json!({
        "main_style": "twintails",
        "bangs_style": "center_part",
        "length": 3.8,
        "volume": 1.12,
        "strand_count": 14
    }))?;
    bridge.apply_style_materials(json!({
        "style": "stylized_anime",
        "palette": {
            "skin": "#FCE4D6", "hair": "#D8DCF0", "eyes": "#4A9E86",
            "outfit_primary": "#F4F5FA", "outfit_secondary": "#2D3B5E",
            "accent": "#E0B94A", "leggings": "#24232C", "boots": "#4A3128"
        }
    }))?;

    let state = bridge.get_scene_state()?;
    let floating = find_floating_objects(&state, 0.06);
    if !floating.is_empty() {
        return Err(format!("Smoke v3.1 piezas flotando: {:?}", floating));
    }
    let cap_dir = PathBuf::from("logs").join("captures");
    let _ = fs::create_dir_all(&cap_dir);
    let f_head = capture_clean_view(bridge, eyes, &cap_dir.join("smoke_v31_head.jpg"), "head_closeup", "MATERIAL", 512)?;
    let f_front = capture_clean_view(bridge, eyes, &cap_dir.join("smoke_v31_front.jpg"), "front", "MATERIAL", 512)?;
    let f_3q = capture_clean_view(bridge, eyes, &cap_dir.join("smoke_v31_3q.jpg"), "three_quarter", "MATERIAL", 512)?;
    let img_head = image::load_from_memory(&f_head.jpeg_bytes).map_err(|e| e.to_string())?;
    let img_front = image::load_from_memory(&f_front.jpeg_bytes).map_err(|e| e.to_string())?;
    let img_3q = image::load_from_memory(&f_3q.jpeg_bytes).map_err(|e| e.to_string())?;
    let collage_path = cap_dir.join("smoke_v31_collage.jpg");
    let collage = build_comparison_collage_from_images(&img_head, &img_front, &img_3q, Some(collage_path.clone()))?;
    if collage.width != COLLAGE_WIDTH || collage.height != COLLAGE_HEIGHT {
        return Err("Collage dimensiones invalidas".to_string());
    }
    println!("[smoke-v31] OK en {:.2}s | 0 piezas flotando", started.elapsed().as_secs_f32());
    Ok(collage_path)
}

/// Mandatory V.Art.3.2.1 live Blender 5.3 smoke test (`--smoke-v321`):
/// 1. Executes an isolated anatomical training drill (`TrainingModule::Face`) via IPC.
/// 2. Validates a 3-image Multi-Reference Manifest (`anatomy`, `face`, `hair`) + Existence Lock.
/// 3. Builds a complete patched `semi_realistic_pbr` character (clean bisected garment hems,
///    matte multi-strand hair, relaxed eyelids/lashes, denoised EEVEE studio capture), verifies 0 floating
///    pieces, and saves `logs/captures/smoke_v321_face.jpg`, `smoke_v321_full.jpg`, and `smoke_v321_collage.jpg`.
pub fn run_v321_smoke_test(
    eyes: &Eyes,
    bridge: &BlenderBridge,
    kill_switch: &KillSwitch,
) -> Result<(PathBuf, PathBuf), String> {
    let started = Instant::now();
    let health = bridge.ping();
    if !health.online {
        return Err(format!(
            "Puente IPC no conectado en {}. Abre Blender con --python bridge\\doto_bridge.py.",
            bridge.endpoint()
        ));
    }

    println!(
        "[smoke-v321] Conectado a Blender {} via IPC ({})",
        health.blender_version.as_deref().unwrap_or("5.3"),
        bridge.endpoint()
    );

    // 1. Isolated anatomical training drill (using tempdir stores so user knowledge/ stays clean!)
    let tmp_dir = env::temp_dir().join("doto_smoke_v321_train");
    let _ = fs::create_dir_all(&tmp_dir);
    let mut tmp_store = KnowledgeStore::load_or_create(
        tmp_dir.join("smoke_knowledge.json"),
        tmp_dir.join("smoke_seen.json"),
    )?;
    let mut tmp_err_mem = ArtErrorMemory::open(tmp_dir.join("smoke_art_err.json"))?;
    let fetcher = ResearchFetcher::new()?;
    let train_rep = run_art_training_module(
        TrainingModule::Face,
        None, // objective geometry mode -> fast deterministic verification
        eyes,
        bridge,
        kill_switch,
        &mut tmp_store,
        &mut tmp_err_mem,
        &fetcher,
        false,
    )?;
    println!(
        "[smoke-v321] 1/3 Entrenamiento anatomico '{}' OK (aprobado={}, score={:.2}, flotantes={})",
        train_rep.module.as_str(),
        train_rep.passed_threshold,
        train_rep.best_score,
        train_rep.floating_count
    );
    let _ = fs::remove_dir_all(&tmp_dir);

    // 2. Multi-Reference Director (3 mapped zone images) + Existence Lock validation
    let cap_dir = PathBuf::from("logs").join("captures");
    let ref_dir = cap_dir.join("smoke_v321_refs");
    let _ = fs::create_dir_all(&ref_dir);
    let ref_anatomy = ref_dir.join("ref_anatomy.png");
    let ref_face = ref_dir.join("ref_face.jpg");
    let ref_hair = ref_dir.join("ref_hair.png");
    if let Some(ref p) = train_rep.capture_path {
        let _ = fs::copy(p, &ref_face);
    }
    for (p, col) in [
        (&ref_anatomy, image::Rgb([72, 78, 92])),
        (&ref_face, image::Rgb([190, 152, 138])),
        (&ref_hair, image::Rgb([42, 38, 46])),
    ] {
        if !p.is_file() {
            let _ = image::RgbImage::from_pixel(128, 128, col).save(p);
        }
    }
    let ref_spec = format!(
        "anatomy={}, face={}, hair={}",
        ref_anatomy.display(),
        ref_face.display(),
        ref_hair.display()
    );
    let manifest = MultiRefManifest::parse_inline_ref_map(&ref_spec)?;
    let loaded_refs = manifest.load_images(&ref_dir)?;
    let dummy_dossier = crate::learning::character_research::parse_dossier_from_text(
        "Smoke Archetype",
        "Semi-realistic PBR martial artist, height 167 cm, long layered hair.",
        vec![],
        vec![],
    );
    match verify_character_existence("Smoke Archetype", &dummy_dossier, loaded_refs.len(), 0, 0) {
        ExistenceVerdict::Verified {
            evidence_summary, ..
        } => println!(
            "[smoke-v321] 2/3 Candado existencia + Multi-Ref OK ({} zonas: {}) | {}",
            loaded_refs.len(),
            loaded_refs.zone_summary(),
            evidence_summary
        ),
        ExistenceVerdict::BlockedMissingReferences { reason, .. } => {
            return Err(format!("Candado de existencia bloqueo smoke-v321: {reason}"));
        }
    }

    // 3. Full patched semi_realistic_pbr build (clean bisected hems, natural matte hair, relaxed eyelids, denoised capture)
    let (v32_face, v32_full) = run_v32_smoke_test(eyes, bridge)?;
    let face_out = cap_dir.join("smoke_v321_face.jpg");
    let full_out = cap_dir.join("smoke_v321_full.jpg");
    let _ = fs::copy(&v32_face, &face_out);
    let _ = fs::copy(&v32_full, &full_out);

    let f_front = capture_clean_view(
        bridge,
        eyes,
        &cap_dir.join("smoke_v321_front.jpg"),
        "front",
        "MATERIAL",
        512,
    )?;
    let f_3q = capture_clean_view(
        bridge,
        eyes,
        &cap_dir.join("smoke_v321_3q.jpg"),
        "three_quarter",
        "MATERIAL",
        512,
    )?;
    let collage_out = cap_dir.join("smoke_v321_collage.jpg");
    let _ = build_comparison_collage(
        loaded_refs.best_base64_for_phase(1),
        &f_front,
        &f_3q,
        Some(collage_out.clone()),
    )?;

    let _ = bridge.set_viewport_camera("three_quarter", None, "MATERIAL", false);
    println!(
        "[smoke-v321] 3/3 OK en {:.2}s | face={} | full={} | collage={}",
        started.elapsed().as_secs_f32(),
        face_out.display(),
        full_out.display(),
        collage_out.display()
    );
    Ok((face_out, full_out))
}

pub fn run_bridge_smoke_test(eyes: &Eyes, bridge: &BlenderBridge) -> Result<PathBuf, String> {
    run_v32_smoke_test(eyes, bridge).map(|(_, full)| full)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::character_research::parse_dossier_from_text;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn sculptor_and_bridge_contain_zero_hardcoded_character_recipes() {
        let sculptor_src = include_str!("sculptor.rs");
        let prod_sculptor = sculptor_src.split("#[cfg(test)]").next().unwrap_or(sculptor_src);
        let lower_s = prod_sculptor.to_ascii_lowercase();
        assert!(
            !lower_s.contains("frieren") && !lower_s.contains("tifa") && !lower_s.contains("koyuki"),
            "Production code in sculptor.rs must contain ZERO hardcoded character recipes!"
        );

        let bridge_src = include_str!("../../bridge/doto_bridge.py");
        let lower_b = bridge_src.to_ascii_lowercase();
        assert!(
            !lower_b.contains("frieren") && !lower_b.contains("tifa") && !lower_b.contains("koyuki"),
            "bridge/doto_bridge.py must contain ZERO hardcoded character recipes!"
        );
    }

    #[test]
    fn dossier_truth_priority_overrides_4b_height_and_hairstyle_hallucinations() {
        // Simulates the exact v3.1 bug: 4B hallucinated 1.70m and ponytail when dossier verifies 152cm and twintails
        let dossier = parse_dossier_from_text(
            "Elven Mage",
            "Anime character. Petite female elven mage, height 152 cm, silver-white hair tied in twintails, green eyes, pointed elf ears, white cape, white dress, black tights, brown boots.",
            vec![],
            vec![],
        );

        let mut bp = generic_character_agnostic_blueprint("Elven Mage");
        bp.body_params.total_height = 1.70; // Hallucinated!
        bp.hair_params.main_style = "ponytail".to_string(); // Hallucinated!
        bp.art_style = ArtStyle::SemiRealisticPbr; // Wrong style!

        let fixes = reconcile_blueprint_with_dossier(&mut bp, &dossier);
        assert!(!fixes.is_empty());
        assert!((bp.body_params.total_height - 1.52).abs() < 1e-3);
        assert_eq!(bp.hair_params.main_style, "twintails");
        assert_eq!(bp.art_style, ArtStyle::StylizedAnime);
        assert!(bp
            .head_attachments
            .iter()
            .any(|a| a.shape == "tapered_ear"));
    }

    #[test]
    fn refinement_on_no_verdict_always_propagates_real_parameter_changes() {
        let mut bp = generic_character_agnostic_blueprint("Test Hero");

        // Case 1: Explicit param_adjustments on Phase 2
        let crit_explicit = PhaseBinaryCritique {
            verdict: BinaryVerdict::No,
            quality_score: 0.45,
            confidence: 0.88,
            reasoning: "Cabello muy corto y poco volumen".to_string(),
            param_adjustments: json!({"main_style": "twintails", "length": 4.6, "strand_count": 20}),
        };
        assert!(apply_phase_refinement(2, &mut bp, &crit_explicit));
        assert_eq!(bp.hair_params.main_style, "twintails");
        assert!((bp.hair_params.length - 4.6).abs() < 1e-3);
        assert_eq!(bp.hair_params.strand_count, 20);

        // Case 2: Empty param_adjustments on Phase 1 still mutates based on reasoning (never repeats identical attempt!)
        let old_jaw = bp.body_params.jaw_width;
        let crit_empty = PhaseBinaryCritique {
            verdict: BinaryVerdict::No,
            quality_score: 0.42,
            confidence: 0.80,
            reasoning: "La mandibula quedo algo triangular".to_string(),
            param_adjustments: json!({}),
        };
        assert!(apply_phase_refinement(1, &mut bp, &crit_empty));
        assert!(bp.body_params.jaw_width > old_jaw);
    }

    #[test]
    fn overall_score_uses_clamped_quality_score_and_persists_readiness_atomically() {
        let phases = vec![
            PhaseBuildReport {
                phase_number: 1,
                phase_id: "anatomia_y_rostro".into(),
                phase_title: "Anatomia".into(),
                approved: true,
                final_quality_score: enforce_binary_verdict_invariant(BinaryVerdict::Si, 0.80),
                final_confidence: 0.95,
                floating_count: 0,
                rounds: vec![],
            },
            PhaseBuildReport {
                phase_number: 2,
                phase_id: "cabello_multicapa".into(),
                phase_title: "Cabello".into(),
                approved: false,
                final_quality_score: enforce_binary_verdict_invariant(BinaryVerdict::No, 0.92),
                final_confidence: 0.92,
                floating_count: 0,
                rounds: vec![],
            },
        ];
        let overall = compute_overall_quality_score(&phases);
        assert!((overall - 0.675).abs() < 1e-4);

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_v32_diag_{nanos}"));
        let path = dir.join("hero_diagnostic.json");
        let diag = CharacterProjectDiagnostic {
            schema_version: "3.2".into(),
            character: "Hero".into(),
            art_style: ArtStyle::SemiRealisticPbr,
            completed_at: Utc::now().to_rfc3339(),
            interrupted_partial: false,
            elapsed_secs: 35.0,
            capture_dir: "logs/captures/project_hero".into(),
            blend_file: Some("output/hero_test.blend".into()),
            dossier_file: Some("logs/captures/project_hero/character_dossier.json".into()),
            reference_images: vec![],
            final_captures: vec![],
            dossier: None,
            blueprint: generic_character_agnostic_blueprint("Hero"),
            overall_score: overall,
            approved_phases: 1,
            total_phases: 3,
            floating_objects: vec![],
            production_readiness: ProductionReadiness::default(),
            phases,
            lessons_learned: vec![],
            detected_limits: vec![],
        };
        save_project_diagnostic_atomic(&path, &diag).unwrap();
        assert!(path.is_file());
        let _ = fs::remove_dir_all(&dir);
    }
}

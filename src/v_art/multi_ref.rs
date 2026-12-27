use crate::brain::planner::normalize_spanish;
use crate::brain::ImageInput;
use crate::eyes::capture::encode_image_to_frame;
use crate::learning::character_research::CharacterDossier;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MIN_MULTI_REFS: usize = 1;
pub const MAX_MULTI_REFS: usize = 10;

/// Supported semantic zones for mapped multi-reference character sheets (1 to 10 images).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "snake_case")]
pub enum RefZone {
    Anatomy,
    Face,
    Hair,
    OutfitUpper,
    OutfitLower,
    Accessories,
    PaletteStyle,
    General,
}

impl RefZone {
    pub fn as_str(&self) -> &'static str {
        match self {
            RefZone::Anatomy => "anatomy",
            RefZone::Face => "face",
            RefZone::Hair => "hair",
            RefZone::OutfitUpper => "outfit_upper",
            RefZone::OutfitLower => "outfit_lower",
            RefZone::Accessories => "accessories",
            RefZone::PaletteStyle => "palette_style",
            RefZone::General => "general",
        }
    }

    pub fn parse_strict(raw: &str) -> Result<Self, String> {
        let norm = normalize_spanish(raw).replace(['-', ' '], "_");
        match norm.as_str() {
            "anatomy" | "anatomia" | "body" | "cuerpo" | "silueta" | "turnaround" => {
                Ok(RefZone::Anatomy)
            }
            "face" | "rostro" | "cara" | "head" | "cabeza" | "ojos" | "eyes" => Ok(RefZone::Face),
            "hair" | "cabello" | "pelo" | "peinado" => Ok(RefZone::Hair),
            "outfit_upper" | "upper" | "top" | "ropa_superior" | "torso" | "capa" | "cape" => {
                Ok(RefZone::OutfitUpper)
            }
            "outfit_lower" | "lower" | "bottom" | "ropa_inferior" | "falda" | "skirt" | "boots" => {
                Ok(RefZone::OutfitLower)
            }
            "accessories" | "accesorios" | "props" | "detalles" => Ok(RefZone::Accessories),
            "palette_style" | "palette" | "paleta" | "style" | "estilo" | "color" | "colores" => {
                Ok(RefZone::PaletteStyle)
            }
            "general" | "ref" | "all" => Ok(RefZone::General),
            _ => Err(format!(
                "Zona de referencia desconocida '{}'. Zonas validas: anatomy, face, hair, outfit_upper, outfit_lower, accessories, palette_style.",
                raw
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MappedReference {
    pub zone: RefZone,
    pub path: String,
    #[serde(default)]
    pub notes: String,
}

/// Validated multi-reference manifest mapping 1 to 10 images to explicit character zones.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MultiRefManifest {
    pub references: Vec<MappedReference>,
}

/// Loaded multi-reference images ready for phase-aware collage assembly.
#[derive(Debug, Clone, Default)]
pub struct LoadedMultiRefs {
    pub entries: Vec<(RefZone, PathBuf, ImageInput)>,
}

impl LoadedMultiRefs {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn paths(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|(z, p, _)| format!("{}={}", z.as_str(), p.display()))
            .collect()
    }

    pub fn all_images(&self) -> Vec<ImageInput> {
        self.entries.iter().map(|(_, _, img)| img.clone()).collect()
    }

    /// Selects the highest-priority reference image for each V.Art phase:
    /// - Phase 1 (Anatomy & Face): `Face` -> `Anatomy` -> `General` -> first available
    /// - Phase 2 (Layered Hair): `Hair` -> `Face` -> `Anatomy` -> `General` -> first available
    /// - Phase 3 (Garments & Palette/Shading): `PaletteStyle` -> `OutfitUpper` -> `OutfitLower` -> `Accessories` -> `Anatomy` -> first available
    pub fn best_base64_for_phase(&self, phase_number: usize) -> Option<&str> {
        let priority: &[RefZone] = match phase_number {
            1 => &[RefZone::Face, RefZone::Anatomy, RefZone::General],
            2 => &[RefZone::Hair, RefZone::Face, RefZone::Anatomy, RefZone::General],
            _ => &[
                RefZone::PaletteStyle,
                RefZone::OutfitUpper,
                RefZone::OutfitLower,
                RefZone::Accessories,
                RefZone::Anatomy,
                RefZone::General,
            ],
        };
        for target in priority {
            if let Some((_, _, img)) = self.entries.iter().find(|(z, _, _)| z == target) {
                return Some(img.base64_data.as_str());
            }
        }
        self.entries.first().map(|(_, _, img)| img.base64_data.as_str())
    }

    /// Selects up to 2 diverse key images (preferring `Anatomy`/`PaletteStyle` + `Face`) for Blueprint synthesis.
    pub fn blueprint_images(&self) -> Vec<ImageInput> {
        let mut out = Vec::new();
        for z in [
            RefZone::Anatomy,
            RefZone::PaletteStyle,
            RefZone::Face,
            RefZone::Hair,
            RefZone::OutfitUpper,
            RefZone::General,
        ] {
            if let Some((_, _, img)) = self.entries.iter().find(|(rz, _, _)| *rz == z) {
                if !out.iter().any(|existing: &ImageInput| existing.label == img.label) {
                    out.push(img.clone());
                }
            }
            if out.len() >= 2 {
                break;
            }
        }
        if out.is_empty() {
            if let Some((_, _, img)) = self.entries.first() {
                out.push(img.clone());
            }
        }
        out
    }

    pub fn zone_summary(&self) -> String {
        let mut grouped: BTreeMap<&'static str, usize> = BTreeMap::new();
        for (z, _, _) in &self.entries {
            *grouped.entry(z.as_str()).or_insert(0) += 1;
        }
        grouped
            .into_iter()
            .map(|(k, v)| format!("{k}({v})"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

impl MultiRefManifest {
    /// Enforces the strict 1..=10 multi-reference capacity constraint.
    pub fn validate(&self) -> Result<(), String> {
        let count = self.references.len();
        if count < MIN_MULTI_REFS {
            return Err(
                "El manifiesto multi-referencia requiere al menos 1 imagen mapeada (minimo 1, maximo 10)."
                    .to_string(),
            );
        }
        if count > MAX_MULTI_REFS {
            return Err(format!(
                "Demasiadas imagenes de referencia ({count} > maximo permitido {MAX_MULTI_REFS}). Reduce a 1..=10 imagenes."
            ));
        }
        for r in &self.references {
            if r.path.trim().is_empty() {
                return Err(format!(
                    "Ruta de imagen vacia para la zona '{}'.",
                    r.zone.as_str()
                ));
            }
        }
        Ok(())
    }

    /// Parses inline CLI syntax: `anatomy=1.png, face=2.png, hair=3.png`
    pub fn parse_inline_ref_map(spec: &str) -> Result<Self, String> {
        let mut references = Vec::new();
        for raw_pair in spec.split([',', ';']) {
            let pair = raw_pair.trim();
            if pair.is_empty() {
                continue;
            }
            let (zone_str, path_str) = pair.split_once('=').ok_or_else(|| {
                format!(
                    "Formato invalido en ref_map '{}'. Usa 'zona=ruta_imagen' (ej: anatomy=1.png, face=2.png).",
                    pair
                )
            })?;
            let zone = RefZone::parse_strict(zone_str.trim())?;
            let path = path_str.trim().trim_matches('"').trim_matches('\'').to_string();
            references.push(MappedReference {
                zone,
                path,
                notes: String::new(),
            });
        }
        let manifest = Self { references };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Loads and validates a JSON manifest file (`{"references":[{"zone":"face","path":"2.png"},...]}`).
    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer manifiesto '{}': {e}", path.display()))?;
        let manifest: Self = serde_json::from_str(&raw)
            .map_err(|e| format!("JSON invalido en manifiesto '{}': {e}", path.display()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Loads all referenced images from disk (resolving relative paths against `base_dir` and `study_inbox/`).
    pub fn load_images(&self, base_dir: &Path) -> Result<LoadedMultiRefs, String> {
        self.validate()?;
        let inbox = Path::new("study_inbox");
        let mut entries = Vec::with_capacity(self.references.len());

        for m in &self.references {
            let p = resolve_image_path(&m.path, base_dir, inbox).ok_or_else(|| {
                format!(
                    "Imagen de referencia no encontrada para zona '{}': '{}' (buscado en ruta directa, '{}' y 'study_inbox/').",
                    m.zone.as_str(),
                    m.path,
                    base_dir.display()
                )
            })?;
            let img = image::open(&p)
                .map_err(|e| format!("No se pudo decodificar imagen '{}': {e}", p.display()))?;
            let frame = encode_image_to_frame(
                img,
                768,
                format!("ref_{}_{}", m.zone.as_str(), entries.len() + 1),
                None,
            )?;
            entries.push((
                m.zone,
                p,
                ImageInput::jpeg(
                    frame.base64_jpeg,
                    format!("Referencia zona {}: {}", m.zone.as_str(), m.path),
                ),
            ));
        }
        Ok(LoadedMultiRefs { entries })
    }
}

fn resolve_image_path(raw: &str, base_dir: &Path, inbox_dir: &Path) -> Option<PathBuf> {
    let direct = PathBuf::from(raw);
    if direct.is_file() {
        return Some(direct);
    }
    let in_base = base_dir.join(raw);
    if in_base.is_file() {
        return Some(in_base);
    }
    let in_inbox = inbox_dir.join(raw);
    if in_inbox.is_file() {
        return Some(in_inbox);
    }
    None
}

/// Extracts an optional `ref_map: ...` or `ref_manifest: ...` clause from a user CLI command,
/// returning `(cleaned_command, Option<MultiRefManifest>)`.
pub fn extract_multi_ref_from_command(cmd: &str) -> Result<(String, Option<MultiRefManifest>), String> {
    let lower = cmd.to_ascii_lowercase();
    if let Some(pos) = lower.find("ref_map:") {
        let before = cmd[..pos].trim().to_string();
        let after = cmd[pos + "ref_map:".len()..].trim();
        let manifest = MultiRefManifest::parse_inline_ref_map(after)?;
        return Ok((before, Some(manifest)));
    }
    if let Some(pos) = lower.find("ref_manifest:") {
        let before = cmd[..pos].trim().to_string();
        let after = cmd[pos + "ref_manifest:".len()..].trim().trim_matches('"');
        let manifest = MultiRefManifest::load_json(Path::new(after))?;
        return Ok((before, Some(manifest)));
    }
    Ok((cmd.trim().to_string(), None))
}

/// Result of the V.Art.3.2.1 Existence Lock evaluated BEFORE touching Blender.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExistenceVerdict {
    Verified {
        evidence_summary: String,
        dossier_sources: usize,
        image_count: usize,
    },
    BlockedMissingReferences {
        character_name: String,
        reason: String,
        user_request: String,
    },
}

/// **Existence Lock:** Verifies real evidence exists before building any character in Blender:
/// - If the user explicitly supplied a `MultiRefManifest` (1..=10 valid images) or matching local
///   `study_inbox/` references -> APPROVED (supports OCs and real characters alike).
/// - Otherwise requires BOTH real web dossier evidence (`sources >= 1` or `raw_snippets >= 1`)
///   AND at least 1 valid downloaded reference image.
/// - If evidence is missing (character does not exist or has zero usable visual references),
///   returns `BlockedMissingReferences` so Doto halts cleanly and explicitly asks the user for images.
pub fn verify_character_existence(
    character_name: &str,
    dossier: &CharacterDossier,
    explicit_user_refs: usize,
    inbox_matched_refs: usize,
    web_downloaded_refs: usize,
) -> ExistenceVerdict {
    let total_images = explicit_user_refs + inbox_matched_refs + web_downloaded_refs;
    let dossier_sources = dossier.sources.len().max(dossier.raw_snippets.len());

    // Case 1: User explicitly supplied mapped references (1..=10) or local study_inbox references
    if explicit_user_refs > 0 || inbox_matched_refs > 0 {
        return ExistenceVerdict::Verified {
            evidence_summary: format!(
                "Confirmado para '{}': {} imagen(es) locales/mapeadas + {} fuente(s) web.",
                character_name,
                explicit_user_refs + inbox_matched_refs,
                dossier_sources
            ),
            dossier_sources,
            image_count: total_images,
        };
    }

    // Case 2: Web-researched existing character with BOTH factual web evidence AND downloaded visual references
    if dossier_sources > 0 && web_downloaded_refs > 0 {
        return ExistenceVerdict::Verified {
            evidence_summary: format!(
                "Existencia confirmada para '{}': {} fuente(s) verificadas + {} imagen(es) de referencia.",
                character_name, dossier_sources, web_downloaded_refs
            ),
            dossier_sources,
            image_count: total_images,
        };
    }

    // Case 3: Insufficient evidence -> STOP before touching Blender and ask the user for references!
    let reason = if dossier_sources == 0 && total_images == 0 {
        format!(
            "No se encontro evidencia real ni imagenes de referencia para '{}'.",
            character_name
        )
    } else if total_images == 0 {
        format!(
            "Se hallaron {} fuente(s) de texto para '{}', pero 0 imagenes de referencia utilizables.",
            dossier_sources, character_name
        )
    } else {
        format!(
            "No se encontro ficha verificable para '{}' en fuentes web y no hay referencias locales confiables.",
            character_name
        )
    };

    let user_request = format!(
        "Construccion detenida por Candado de Existencia: {reason}\n\
         Por favor proporciona entre 1 y 10 imagenes de referencia para '{character_name}':\n\
         - Opcion A: coloca las imagenes en `study_inbox/` y vuelve a ejecutar `modela a {character_name}`.\n\
         - Opcion B: pasalas mapeadas por zona directamente:\n\
           modela a {character_name} ref_map: anatomy=1.png, face=2.png, hair=3.png, outfit_upper=4.png"
    );

    ExistenceVerdict::BlockedMissingReferences {
        character_name: character_name.to_string(),
        reason,
        user_request,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::learning::character_research::parse_dossier_from_text;
    use image::{Rgb, RgbImage};
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn existence_lock_rejects_unknown_without_refs_and_approves_with_evidence() {
        let empty_dossier = parse_dossier_from_text("Zorbax9999", "", vec![], vec![]);
        let blocked = verify_character_existence("Zorbax9999", &empty_dossier, 0, 0, 0);
        assert!(matches!(
            blocked,
            ExistenceVerdict::BlockedMissingReferences { .. }
        ));

        // Even with web snippets, 0 usable images must still ask user for references
        let text_only = parse_dossier_from_text(
            "Obscure Char",
            "Height 165 cm",
            vec!["https://example.org/wiki".into()],
            vec!["snippet".into()],
        );
        let blocked_no_img = verify_character_existence("Obscure Char", &text_only, 0, 0, 0);
        assert!(matches!(
            blocked_no_img,
            ExistenceVerdict::BlockedMissingReferences { .. }
        ));

        // Real dossier + downloaded web reference -> Approved!
        let ok_web = verify_character_existence("Known Hero", &text_only, 0, 0, 2);
        assert!(matches!(ok_web, ExistenceVerdict::Verified { .. }));

        // User-supplied mapped references (even for OC with 0 web hits) -> Approved!
        let ok_oc = verify_character_existence("My OC", &empty_dossier, 3, 0, 0);
        assert!(matches!(ok_oc, ExistenceVerdict::Verified { .. }));
    }

    #[test]
    fn multi_ref_manifest_accepts_1_to_10_zones_and_rejects_over_10() {
        let (clean, parsed) = extract_multi_ref_from_command(
            "modela a Heroine ref_map: anatomy=1.png, face=2.png, hair=3.png, outfit_upper=4.png, palette_style=5.png",
        )
        .unwrap();
        assert_eq!(clean, "modela a Heroine");
        let manifest = parsed.unwrap();
        assert_eq!(manifest.references.len(), 5);
        assert_eq!(manifest.references[0].zone, RefZone::Anatomy);
        assert_eq!(manifest.references[1].zone, RefZone::Face);
        assert_eq!(manifest.references[2].zone, RefZone::Hair);
        assert_eq!(manifest.references[3].zone, RefZone::OutfitUpper);
        assert_eq!(manifest.references[4].zone, RefZone::PaletteStyle);

        // Reject > 10 images strictly
        let eleven = (1..=11)
            .map(|i| format!("anatomy={i}.png"))
            .collect::<Vec<_>>()
            .join(", ");
        let err = MultiRefManifest::parse_inline_ref_map(&eleven).unwrap_err();
        assert!(err.contains("10"));

        // Reject 0 images
        assert!(MultiRefManifest::parse_inline_ref_map("").is_err());

        // Test loading actual images from tempdir & zone priority per phase
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_multiref_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        let p_face = dir.join("face.png");
        let p_hair = dir.join("hair.png");
        let p_out = dir.join("outfit.png");
        RgbImage::from_pixel(64, 64, Rgb([220, 100, 100])).save(&p_face).unwrap();
        RgbImage::from_pixel(64, 64, Rgb([100, 220, 100])).save(&p_hair).unwrap();
        RgbImage::from_pixel(64, 64, Rgb([100, 100, 220])).save(&p_out).unwrap();

        let m = MultiRefManifest::parse_inline_ref_map(
            "face=face.png, hair=hair.png, outfit_upper=outfit.png",
        )
        .unwrap();
        let loaded = m.load_images(&dir).unwrap();
        assert_eq!(loaded.len(), 3);
        assert_eq!(
            loaded.best_base64_for_phase(1),
            Some(loaded.entries[0].2.base64_data.as_str())
        );
        assert_eq!(
            loaded.best_base64_for_phase(2),
            Some(loaded.entries[1].2.base64_data.as_str())
        );
        assert_eq!(
            loaded.best_base64_for_phase(3),
            Some(loaded.entries[2].2.base64_data.as_str())
        );
        let _ = fs::remove_dir_all(&dir);
    }
}

pub mod capture;

use crate::brain::json_tolerant::{
    deserialize_hotkeys_or_vec, deserialize_string_or_vec, deserialize_tolerant_f32,
    deserialize_tolerant_opt_string, deserialize_tolerant_string,
};
use crate::brain::planner::normalize_spanish;
use crate::brain::{Brain, ImageInput};
use crate::hands::shortcuts::{is_safe_retry_hotkey, BLENDER_53_CHEATSHEET};
use crate::hands::{GuiAction, Hands, MouseButton};
pub use capture::{
    build_comparison_collage, build_comparison_collage_from_images, build_head_zoom_collage,
    capture_blender_frame, pixel_change_ratio, CapturedFrame, COLLAGE_HEIGHT, COLLAGE_WIDTH,
    HEAD_ZOOM_COLLAGE_HEIGHT, HEAD_ZOOM_COLLAGE_WIDTH,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

/// Minimum quantitative pixel difference (3.0%) required to count as a real geometry/shading change.
/// Prevents false positives (~2.6%) from merely pressing `Tab` + `Numpad1` without editing anything.
pub const MIN_REAL_PIXEL_CHANGE_RATIO: f32 = 0.03;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum BinaryVerdict {
    #[serde(rename = "SI")]
    Si,
    #[serde(rename = "NO")]
    No,
}

/// Phase-specific binary critique separating real visual quality (`quality_score`) from
/// the judge's certainty (`confidence`), with hard invariants enforced in Rust.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhaseBinaryCritique {
    pub verdict: BinaryVerdict,
    pub quality_score: f32,
    pub confidence: f32,
    pub reasoning: String,
    #[serde(default)]
    pub param_adjustments: Value,
}

#[derive(Debug, Deserialize)]
struct LlmPhaseBinaryCritique {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    verdict: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_f32")]
    quality_score: f32,
    #[serde(default, deserialize_with = "deserialize_tolerant_f32")]
    confidence: f32,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    reasoning: String,
    #[serde(default)]
    param_adjustments: Value,
}

/// Hard Rust invariant preventing contradictory verdicts like `NO (0.92)` or `SI (0.30)`:
/// - `NO` is ALWAYS clamped to `quality_score <= 0.55`.
/// - `SI` is ALWAYS clamped to `quality_score >= 0.65`.
pub fn enforce_binary_verdict_invariant(verdict: BinaryVerdict, raw_quality_score: f32) -> f32 {
    let s = if raw_quality_score.is_finite() {
        raw_quality_score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    match verdict {
        BinaryVerdict::No => s.min(0.55),
        BinaryVerdict::Si => s.max(0.65),
    }
}

/// Parses raw LLM binary critique fields and enforces the hard `quality_score` invariant.
pub fn parse_and_clamp_phase_critique(
    raw_verdict: &str,
    raw_quality_score: f32,
    raw_confidence: f32,
    raw_reasoning: &str,
    param_adjustments: Value,
) -> PhaseBinaryCritique {
    let v_norm = normalize_spanish(raw_verdict);
    let verdict = if v_norm == "si" || v_norm == "yes" || v_norm.starts_with("si ") {
        BinaryVerdict::Si
    } else {
        BinaryVerdict::No
    };
    // If LLM forgot `quality_score` (0.0) on a SI verdict, clamp raises it to >= 0.65;
    // if LLM sent 0.92 on a NO verdict, clamp forces it to <= 0.55.
    let quality_score = enforce_binary_verdict_invariant(verdict, raw_quality_score);
    let confidence = if raw_confidence.is_finite() && raw_confidence > 0.0 {
        raw_confidence.clamp(0.0, 1.0)
    } else {
        0.70
    };
    let reasoning = if raw_reasoning.trim().is_empty() {
        match verdict {
            BinaryVerdict::Si => "La fase cumple proporciones y conexion limpias frente a la referencia.".to_string(),
            BinaryVerdict::No => "Requiere ajuste parametrico para acercarse mejor a la referencia.".to_string(),
        }
    } else {
        raw_reasoning.trim().to_string()
    };
    let clean_adj = if param_adjustments.is_object() {
        param_adjustments
    } else {
        json!({})
    };

    PhaseBinaryCritique {
        verdict,
        quality_score,
        confidence,
        reasoning,
        param_adjustments: clean_adj,
    }
}

#[derive(Debug, Clone)]
pub struct MultiAngleCapture {
    pub front: CapturedFrame,
    pub profile: CapturedFrame,
    pub top: CapturedFrame,
    pub three_quarter: CapturedFrame,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualCritique {
    pub score: f32,
    pub approved: bool,
    pub observed_changes: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub defects: Vec<String>,
    #[serde(default)]
    pub suggested_manual_fix: Option<String>,
    #[serde(default)]
    pub retry_actions: Vec<GuiAction>,
    #[serde(default)]
    pub pixel_change_ratio: f32,
}

#[derive(Debug, Deserialize)]
struct LlmVisualCritique {
    #[serde(default, deserialize_with = "deserialize_tolerant_f32")]
    score: f32,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    observed_changes: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    defects: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_tolerant_opt_string")]
    suggested_manual_fix: Option<String>,
    #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
    retry_hotkeys: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Eyes {
    pub target_width: u32,
    pub capture_dir: Option<PathBuf>,
}

impl Default for Eyes {
    fn default() -> Self {
        Self {
            target_width: 1024,
            capture_dir: Some(PathBuf::from("logs").join("captures")),
        }
    }
}

impl Eyes {
    pub fn new(target_width: u32, capture_dir: Option<PathBuf>) -> Self {
        Self {
            target_width,
            capture_dir,
        }
    }

    pub fn is_blender_visible(&self) -> bool {
        crate::hands::win32::find_blender_window().is_some()
    }

    pub fn capture_viewport(&self, label: &str) -> Result<CapturedFrame, String> {
        capture_blender_frame(self.target_width, label, self.capture_dir.as_deref())
    }

    /// Coordinated multi-angle inspection with Hands:
    /// Numpad1 (front), Numpad3 (profile), Numpad7 (top), and Middle-Mouse 3/4 orbit.
    pub fn capture_multi_angle(
        &self,
        hands: &Hands,
        prefix: &str,
    ) -> Result<MultiAngleCapture, String> {
        hands.focus_blender()?;
        hands.wait_ms(120)?;

        hands.hotkey("Numpad1")?;
        hands.wait_ms(260)?;
        let front = self.capture_viewport(&format!("{prefix}_frontal_num1"))?;

        hands.hotkey("Numpad3")?;
        hands.wait_ms(260)?;
        let profile = self.capture_viewport(&format!("{prefix}_perfil_num3"))?;

        hands.hotkey("Numpad7")?;
        hands.wait_ms(260)?;
        let top = self.capture_viewport(&format!("{prefix}_superior_num7"))?;

        // Orbit into 3/4 perspective using Middle-Mouse drag over viewport center
        hands.drag_rel(0.55, 0.50, 0.42, 0.42, MouseButton::Middle, 260)?;
        hands.wait_ms(260)?;
        let three_quarter = self.capture_viewport(&format!("{prefix}_tres_cuartos"))?;

        Ok(MultiAngleCapture {
            front,
            profile,
            top,
            three_quarter,
        })
    }

    /// Multimodal visual validation comparing before/after viewport screenshots against visual checks.
    pub fn visual_critique(
        &self,
        brain: &Brain,
        before_img: &CapturedFrame,
        after_img: &CapturedFrame,
        extra_angles: &[&CapturedFrame],
        visual_checks: &[String],
        practice_description: &str,
    ) -> Result<VisualCritique, String> {
        let change_ratio = pixel_change_ratio(before_img, after_img);

        let mut images = vec![
            ImageInput::jpeg(
                before_img.base64_jpeg.clone(),
                format!("ANTES: {}", before_img.label),
            ),
            ImageInput::jpeg(
                after_img.base64_jpeg.clone(),
                format!("DESPUES: {}", after_img.label),
            ),
        ];
        // Include up to 1 extra orthographic/3-4 angle so CPU multimodal inference stays snappy
        for frame in extra_angles.iter().take(1) {
            images.push(ImageInput::jpeg(
                frame.base64_jpeg.clone(),
                format!("ANGULO: {}", frame.label),
            ));
        }

        let checks_text = if visual_checks.is_empty() {
            "- Verificar cambio geometrico o de estado visible y limpio en el viewport de Blender."
                .to_string()
        } else {
            visual_checks
                .iter()
                .map(|c| format!("- {c}"))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let system_prompt = format!(
            "Eres los Ojos criticos de Doto, un artista 3D experto que evalua capturas reales del viewport de Blender 5.3. \
             Evalua UNICAMENTE si se cumplio el micro-objetivo concreto de esta practica (por ejemplo: crear/moldear una curva Bezier, subdividir/extruir/esculpir la malla, o cambiar el sombreado en viewport). \
             NUNCA exijas un personaje completo en una micro-practica aislada. Si el objeto NO cambio de geometria ni shader (solo cambio de modo o vista), asigna score <= 0.35. \
             Responde SOLO con JSON compacto valido en espanol.\n{BLENDER_53_CHEATSHEET}"
        );

        let user_prompt = format!(
            "Micro-objetivo concreto de esta practica en Blender: {}\n\
             Diferencia cuantitativa de pixeles medida entre ANTES y DESPUES: {:.2}%\n\
             Criterios visuales:\n{}\n\n\
             Evalua con honestidad si se logro este micro-objetivo concreto en el viewport. Devuelve EXACTAMENTE este JSON compacto:\n\
             {{\"score\":0.78,\"observed_changes\":\"frase breve\",\"defects\":[],\"suggested_manual_fix\":null,\"retry_hotkeys\":[]}}",
            practice_description,
            change_ratio * 100.0,
            checks_text
        );

        let llm: LlmVisualCritique = brain.chat_json(&system_prompt, &user_prompt, &images, 600)?;

        let mut defects = llm.defects;
        let mut suggested_manual_fix = llm
            .suggested_manual_fix
            .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("null"));

        let (score, approved) = apply_visual_change_guard(
            llm.score,
            change_ratio,
            &mut defects,
            &mut suggested_manual_fix,
        );

        let retry_actions = llm
            .retry_hotkeys
            .into_iter()
            .filter(|k| is_safe_retry_hotkey(k))
            .take(4)
            .map(|keys| GuiAction::Hotkey { keys })
            .collect();

        Ok(VisualCritique {
            score,
            approved,
            observed_changes: llm.observed_changes,
            defects,
            suggested_manual_fix,
            retry_actions,
            pixel_change_ratio: change_ratio,
        })
    }

    /// Evaluates a cumulative Final Exam stage comparing the live Blender viewport capture(s)
    /// directly against character reference images.
    pub fn visual_critique_against_reference(
        &self,
        brain: &Brain,
        stage_name: &str,
        stage_goal: &str,
        before_img: &CapturedFrame,
        after_img: &CapturedFrame,
        references: &[ImageInput],
    ) -> Result<VisualCritique, String> {
        let change_ratio = pixel_change_ratio(before_img, after_img);

        let mut images = Vec::new();
        if let Some(first_ref) = references.first() {
            images.push(first_ref.clone());
        }
        images.push(ImageInput::jpeg(
            before_img.base64_jpeg.clone(),
            format!("ANTES etapa {stage_name}"),
        ));
        images.push(ImageInput::jpeg(
            after_img.base64_jpeg.clone(),
            format!("DESPUES etapa {stage_name}"),
        ));

        let system_prompt = format!(
            "Eres los Ojos criticos de Doto evaluando una etapa acumulativa de modelado de personaje en Blender 5.3 frente a la referencia visual adjunta. \
             Se brutalmente honesto sobre silueta, proporciones y limites reales observados. Sugiere solo ajustes manuales incrementales (NUNCA borrar toda la escena ni usar Ctrl+N). \
             Responde SOLO en JSON compacto valido.\n{BLENDER_53_CHEATSHEET}"
        );

        let user_prompt = format!(
            "Etapa actual: {stage_name}\n\
             Objetivo de la etapa: {stage_goal}\n\
             Cambio de pixeles medido ANTES->DESPUES: {:.2}%\n\
             Devuelve EXACTAMENTE este JSON compacto:\n\
             {{\"score\":0.55,\"observed_changes\":\"que se construyo realmente en Blender\",\"defects\":[\"defecto real 1\"],\"suggested_manual_fix\":\"ajuste incremental breve\",\"retry_hotkeys\":[]}}",
            change_ratio * 100.0
        );

        let llm: LlmVisualCritique = brain.chat_json(&system_prompt, &user_prompt, &images, 550)?;
        let mut defects = llm.defects;
        let mut suggested_manual_fix = llm
            .suggested_manual_fix
            .filter(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("null"));

        let (score, approved) = apply_visual_change_guard(
            llm.score,
            change_ratio,
            &mut defects,
            &mut suggested_manual_fix,
        );

        let retry_actions = llm
            .retry_hotkeys
            .into_iter()
            .filter(|k| is_safe_retry_hotkey(k))
            .take(3)
            .map(|keys| GuiAction::Hotkey { keys })
            .collect();

        Ok(VisualCritique {
            score,
            approved,
            observed_changes: llm.observed_changes,
            defects,
            suggested_manual_fix,
            retry_actions,
            pixel_change_ratio: change_ratio,
        })
    }

    /// Evaluates ONE compact `768x256` 3-panel collage (`[Reference | Front | 3/4]`) for a single
    /// cohesive modeling phase (Phase 1, Phase 2, or Phase 3) using a phase-fair rubric and hard
    /// `SI / NO` quality score invariants.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_phase_collage(
        &self,
        brain: &Brain,
        character_name: &str,
        phase_number: usize,
        phase_title: &str,
        collage: &CapturedFrame,
        current_params_json: &str,
        floating_objects: &[String],
    ) -> PhaseBinaryCritique {
        let layout_desc = if collage.width == HEAD_ZOOM_COLLAGE_WIDTH {
            "Recibes UNA imagen collage head-zoom 512x256 con 2 paneles de primer plano lado a lado:\n\
             [Panel Izquierdo: Retrato/Zoom Referencia | Panel Derecho: Primer Plano 512x512 Cabeza/Rostro 3D Blender]."
        } else {
            "Recibes UNA imagen collage 768x256 con 3 paneles lado a lado:\n\
             [Panel Izquierdo: Referencia | Panel Central: Vista Frontal Blender | Panel Derecho: Vista 3/4 Blender]."
        };

        let rubric = match phase_number {
            1 => "RUBRICA JUSTA FASE 1 (Anatomia y Rostro en Primer Plano): Evalua UNICAMENTE forma ovalada de cabeza/mandibula, nariz esculpida, labios 3D, ubicacion/tamano de ojos empotrados, parpados y conexion de orejas/rasgos. PROHIBIDO reprobar porque aun no tenga cabello ni vestuario final.",
            2 => "RUBRICA JUSTA FASE 2 (Cabello Multicapa en Primer Plano): Evalua UNICAMENTE volumen multicapa, estilo de peinado (coletas gemelas vs cabello largo en capas vs corto/puntas), flequillo respetando ojos y conexion del cabello al craneo frente a la referencia. PROHIBIDO exigir materiales finales si aun no se aplican.",
            _ => "RUBRICA JUSTA FASE 3 (Cuerpo Completo, Vestuario Ajustado, Sombreado e Iluminacion de Estudio): Evalua silueta completa, ajuste de prendas sobre el cuerpo (sin tubos rigidos ni brazos atrapados), fidelidad de paleta de colores, calidad del estilo (PBR semi-realista sin contorno cartoon o Toon anime) y reconocimiento general del personaje.",
        };

        let adjustment_hint = match phase_number {
            1 => "param_adjustments puede ajustar: total_height, head_to_body_ratio, chin_sharpness, jaw_width, shoulder_width, waist_ratio, hip_ratio, eye_color.",
            2 => "param_adjustments puede ajustar: main_style (twintails|ponytail|long_layered_split|short_bob|spiky), bangs_style (center_part|side_sweep|wispy_bangs), mount_height, mount_spread, length, volume, taper, curl, strand_count, bangs_length, bangs_count.",
            _ => "param_adjustments puede ajustar: style (semi_realistic_pbr|stylized_anime), skirt_flare, cape_length, outline_thickness y colores #HEX (skin, hair, eyes, outfit_primary, outfit_secondary, accent, leather, leggings, boots).",
        };

        let system_prompt = format!(
            "Eres el juez visual autocritico de Doto v3.2 evaluando el modelado 3D de \"{character_name}\" en Blender 5.3.\n\
             {layout_desc}\n\
             {rubric}\n\
             Separa estrictamente `quality_score` (calidad real del modelo 0.0..1.0) de `confidence` (seguridad de tu juicio 0.0..1.0):\n\
             - Si `verdict` es \"SI\", `quality_score` debe ser >= 0.65.\n\
             - Si `verdict` es \"NO\", `quality_score` debe ser <= 0.55 y DEBES llenar `param_adjustments` con ajustes concretos para el intento 2.\n\
             {adjustment_hint}\n\
             PROHIBIDO codigo Python. Devuelve SOLO JSON compacto valido."
        );

        let float_note = if floating_objects.is_empty() {
            "Conectividad geometrica verificada: 0 piezas flotando.".to_string()
        } else {
            format!("ALERTA: piezas desconectadas detectadas: {:?}", floating_objects)
        };

        let user_prompt = format!(
            "Fase actual: {phase_number}/3 - {phase_title}\n\
             Parametros actuales de esta fase: {current_params_json}\n\
             {float_note}\n\
             Pregunta directa: Comparando Panel Central y Derecho contra Panel Izquierdo, ¿quedo bien esta fase? Responde SI o NO.\n\
             Devuelve EXACTAMENTE este JSON compacto:\n\
             {{\"verdict\":\"SI|NO\",\"quality_score\":0.75,\"confidence\":0.85,\"reasoning\":\"explicacion directa breve en primera persona\",\"param_adjustments\":{{}}}}"
        );

        let image_input = vec![ImageInput::jpeg(
            collage.base64_jpeg.clone(),
            format!("Collage 768x256 Fase {phase_number} ({phase_title})"),
        )];

        match brain.chat_json::<LlmPhaseBinaryCritique>(&system_prompt, &user_prompt, &image_input, 520) {
            Ok(llm) => {
                // If floating pieces exist, force NO regardless of LLM generosity
                let eff_verdict = if !floating_objects.is_empty() {
                    "NO"
                } else {
                    llm.verdict.as_str()
                };
                parse_and_clamp_phase_critique(
                    eff_verdict,
                    llm.quality_score,
                    llm.confidence,
                    &llm.reasoning,
                    llm.param_adjustments,
                )
            }
            Err(e) => parse_and_clamp_phase_critique(
                "NO",
                0.35,
                0.50,
                &format!("No se pudo completar evaluacion visual ({e}); refinando."),
                json!({}),
            ),
        }
    }
}

/// Objective visual-change guard: rejects false approvals whenever `pixel_change_ratio < 0.03`
/// (e.g. merely toggling Edit Mode + Numpad1 without altering geometry or shading).
pub fn apply_visual_change_guard(
    raw_score: f32,
    change_ratio: f32,
    defects: &mut Vec<String>,
    suggested_manual_fix: &mut Option<String>,
) -> (f32, bool) {
    let mut score = raw_score.clamp(0.0, 1.0);
    if change_ratio < MIN_REAL_PIXEL_CHANGE_RATIO {
        score = score.min(0.35);
        defects.push(format!(
            "Cambio visual insuficiente ({:.2}% < 3.0% pixeles): solo cambio de modo/vista sin alterar geometria ni shader real.",
            change_ratio * 100.0
        ));
        if suggested_manual_fix.is_none() {
            *suggested_manual_fix = Some(
                "Aplicar una transformacion geometrica o de shader medible (ej. F3 Add UV Sphere / Add Bezier, E+Z+1.2+Enter o Shade Smooth)."
                    .to_string(),
            );
        }
    }
    let approved = score >= 0.62 && change_ratio >= MIN_REAL_PIXEL_CHANGE_RATIO;
    (score, approved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::json_tolerant::sanitize_llm_json_value;

    #[test]
    fn llm_visual_critique_accepts_stringified_hotkeys_array() {
        let raw_json = r#"{
            "score": 0.55,
            "observed_changes": "Cambio parcial en la malla",
            "defects": "[\"Falta extrusion limpia\"]",
            "suggested_manual_fix": "Deshacer y repetir extrusion en Edit Mode",
            "retry_hotkeys": "[\"Tab\",\"Ctrl+Alt+Z\"]"
        }"#;

        // Works directly via custom serde deserializer
        let direct: LlmVisualCritique = serde_json::from_str(raw_json).unwrap();
        assert_eq!(direct.retry_hotkeys, vec!["Tab", "Ctrl+Alt+Z"]);
        assert_eq!(direct.defects, vec!["Falta extrusion limpia"]);

        // Also works after raw serde_json::Value pre-sanitization
        let raw_val: serde_json::Value = serde_json::from_str(raw_json).unwrap();
        let clean_val = sanitize_llm_json_value(raw_val);
        let sanitized: LlmVisualCritique = serde_json::from_value(clean_val).unwrap();
        assert_eq!(sanitized.retry_hotkeys, vec!["Tab", "Ctrl+Alt+Z"]);
    }

    #[test]
    fn rejects_false_approval_when_pixel_change_ratio_below_three_percent() {
        let mut defects = Vec::new();
        let mut fix = None;
        // 0.0261 reproduces the exact false positive from toggling Tab + Numpad1 on a cube
        let (score, approved) = apply_visual_change_guard(0.92, 0.0261, &mut defects, &mut fix);
        assert!(!approved);
        assert!(score <= 0.35, "Expected capped score <= 0.35, got {score}");
        assert!(!defects.is_empty());
        assert!(fix.is_some());

        // Real change >= 3.0% allows high score approval
        let mut ok_defects = Vec::new();
        let mut ok_fix = None;
        let (ok_score, ok_approved) =
            apply_visual_change_guard(0.84, 0.095, &mut ok_defects, &mut ok_fix);
        assert!(ok_approved);
        assert!((ok_score - 0.84).abs() < 1e-5);
    }

    #[test]
    fn binary_verdict_invariant_clamps_no_to_055_and_si_to_065() {
        // Reproduces exact v3 bug where LLM returned NO with 0.92 (confidence confused for quality)
        let crit_no = parse_and_clamp_phase_critique(
            "NO",
            0.92,
            0.92,
            "Menton ancho y coletas cortas",
            json!({"length": 4.2}),
        );
        assert_eq!(crit_no.verdict, BinaryVerdict::No);
        assert!(
            crit_no.quality_score <= 0.55,
            "NO verdict must clamp quality_score <= 0.55, got {}",
            crit_no.quality_score
        );
        assert!((crit_no.confidence - 0.92).abs() < 1e-5);

        // SI verdict must guarantee quality_score >= 0.65 even if LLM sends lower number
        let crit_si = parse_and_clamp_phase_critique(
            "SI",
            0.40,
            0.88,
            "Silueta anime limpia y proporcionada",
            json!({}),
        );
        assert_eq!(crit_si.verdict, BinaryVerdict::Si);
        assert!(
            crit_si.quality_score >= 0.65,
            "SI verdict must clamp quality_score >= 0.65, got {}",
            crit_si.quality_score
        );

        // Normal in-range scores remain untouched
        assert!((enforce_binary_verdict_invariant(BinaryVerdict::No, 0.42) - 0.42).abs() < 1e-5);
        assert!((enforce_binary_verdict_invariant(BinaryVerdict::Si, 0.83) - 0.83).abs() < 1e-5);
    }
}

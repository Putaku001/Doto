use crate::brain::guardrail::check_json_no_python;
use crate::brain::planner::normalize_spanish;
use crate::eyes::BinaryVerdict;
use crate::knowledge::write_json_atomic;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

/// Minimum quality score jump (`>= 0.15`) that qualifies a `NO -> refinement` transition as a verified fix
/// even if the retry has not yet crossed `SI`.
pub const MIN_SCORE_IMPROVEMENT_FOR_LESSON: f32 = 0.15;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtErrorLesson {
    pub id: String,
    pub phase: String,
    pub style: String,
    pub failing_symptom: String,
    pub param_diff: Value,
    pub initial_score: f32,
    pub resulting_score: f32,
    pub score_delta: f32,
    pub passed_si: bool,
    pub verified_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtErrorMemoryDoc {
    pub schema_version: String,
    pub branch: String,
    pub last_updated_at: String,
    #[serde(default)]
    pub lessons: Vec<ArtErrorLesson>,
}

impl Default for ArtErrorMemoryDoc {
    fn default() -> Self {
        Self {
            schema_version: "1.0".to_string(),
            branch: "V.Art.3.2.1".to_string(),
            last_updated_at: Utc::now().to_rfc3339(),
            lessons: Vec::new(),
        }
    }
}

/// Persistent failure-to-fix memory stored atomically in `knowledge/art_error_memory.json`.
/// Records every verified transition where a `NO` attempt improved after applying a parameter fix
/// (`SI` or `quality_score` gain >= `0.15`), and injects matching fixes into future `V.Art` sessions.
#[derive(Debug, Clone)]
pub struct ArtErrorMemory {
    path: PathBuf,
    pub doc: ArtErrorMemoryDoc,
}

impl ArtErrorMemory {
    pub fn open_default() -> Result<Self, String> {
        Self::open(Path::new("knowledge").join("art_error_memory.json"))
    }

    pub fn open(path: impl Into<PathBuf>) -> Result<Self, String> {
        let path = path.into();
        let doc = if path.is_file() {
            let raw = fs::read_to_string(&path)
                .map_err(|e| format!("Error leyendo '{}': {e}", path.display()))?;
            serde_json::from_str::<ArtErrorMemoryDoc>(&raw).unwrap_or_default()
        } else {
            ArtErrorMemoryDoc::default()
        };
        Ok(Self { path, doc })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn save_atomic(&mut self) -> Result<(), String> {
        self.doc.last_updated_at = Utc::now().to_rfc3339();
        let val = serde_json::to_value(&self.doc)
            .map_err(|e| format!("Error serializando art_error_memory: {e}"))?;
        check_json_no_python(&val)
            .map_err(|v| format!("Guardrail anti-Python bloqueo art_error_memory: {v}"))?;
        write_json_atomic(&self.path, &self.doc)
    }

    /// Records a verified failure-to-fix correction ONLY if:
    /// - Prior attempt received `BinaryVerdict::No`, AND
    /// - Subsequent attempt achieved `BinaryVerdict::Si` OR improved `quality_score` by `>= 0.15`.
    ///
    /// Returns `Ok(Some(lesson))` when recorded, or `Ok(None)` if criteria were not met.
    #[allow(clippy::too_many_arguments)]
    pub fn record_if_improved(
        &mut self,
        phase: &str,
        style: &str,
        failing_symptom: &str,
        before_params: &Value,
        after_params: &Value,
        initial_verdict: BinaryVerdict,
        initial_score: f32,
        resulting_verdict: BinaryVerdict,
        resulting_score: f32,
    ) -> Result<Option<ArtErrorLesson>, String> {
        if initial_verdict != BinaryVerdict::No {
            return Ok(None);
        }
        let delta = resulting_score - initial_score;
        let passed_si = resulting_verdict == BinaryVerdict::Si;
        if !passed_si && delta + 1e-5 < MIN_SCORE_IMPROVEMENT_FOR_LESSON {
            return Ok(None);
        }

        let param_diff = compute_json_param_diff(before_params, after_params);
        let symptom_clean = failing_symptom.trim();
        let symptom = if symptom_clean.is_empty() {
            "Ajuste de silueta/parametros en reintento".to_string()
        } else {
            symptom_clean.chars().take(240).collect()
        };

        let lesson = ArtErrorLesson {
            id: format!("err_{}", self.doc.lessons.len() + 1),
            phase: phase.trim().to_string(),
            style: style.trim().to_string(),
            failing_symptom: symptom,
            param_diff,
            initial_score: (initial_score * 1000.0).round() / 1000.0,
            resulting_score: (resulting_score * 1000.0).round() / 1000.0,
            score_delta: (delta * 1000.0).round() / 1000.0,
            passed_si,
            verified_at: Utc::now().to_rfc3339(),
        };

        // Avoid exact duplicate symptom+phase+style+diff entries
        let norm_sym = normalize_spanish(&lesson.failing_symptom);
        let already = self.doc.lessons.iter().any(|l| {
            l.phase == lesson.phase
                && l.style == lesson.style
                && normalize_spanish(&l.failing_symptom) == norm_sym
                && l.param_diff == lesson.param_diff
        });
        if !already {
            self.doc.lessons.push(lesson.clone());
            // Keep most recent 120 verified lessons
            if self.doc.lessons.len() > 120 {
                let drop_n = self.doc.lessons.len() - 120;
                self.doc.lessons.drain(0..drop_n);
            }
            self.save_atomic()?;
        }

        Ok(Some(lesson))
    }

    /// Retrieves relevant past failure->fix lessons matching phase and/or style,
    /// prioritized by `passed_si` and highest `resulting_score`.
    pub fn relevant_lessons(
        &self,
        phase_filter: Option<&str>,
        style_filter: Option<&str>,
        limit: usize,
    ) -> Vec<&ArtErrorLesson> {
        let mut scored: Vec<(i32, &ArtErrorLesson)> = self
            .doc
            .lessons
            .iter()
            .map(|l| {
                let mut rank = 0i32;
                if let Some(pf) = phase_filter {
                    if normalize_spanish(&l.phase).contains(&normalize_spanish(pf))
                        || normalize_spanish(pf).contains(&normalize_spanish(&l.phase))
                    {
                        rank += 4;
                    }
                }
                if let Some(sf) = style_filter {
                    if l.style.eq_ignore_ascii_case(sf) {
                        rank += 3;
                    }
                }
                if l.passed_si {
                    rank += 2;
                }
                rank += (l.resulting_score * 10.0) as i32;
                (rank, l)
            })
            .collect();

        scored.sort_by_key(|b| std::cmp::Reverse(b.0));
        scored.into_iter().take(limit).map(|(_, l)| l).collect()
    }

    /// Formats relevant failure->fix lessons as a concise prompt block injected at session start
    /// so `V.Art` avoids repeating known visual defects across sessions.
    pub fn format_lessons_for_prompt(
        &self,
        phase_filter: Option<&str>,
        style_filter: Option<&str>,
        limit: usize,
    ) -> String {
        let lessons = self.relevant_lessons(phase_filter, style_filter, limit);
        if lessons.is_empty() {
            return String::new();
        }
        let mut lines = vec![
            "MEMORIA PERSISTENTE DE CORRECCIONES VERIFICADAS (NO REPETIR ESTOS FALLOS):"
                .to_string(),
        ];
        for l in lessons {
            let diff_str = serde_json::to_string(&l.param_diff).unwrap_or_else(|_| "{}".into());
            lines.push(format!(
                "- [{} | {}] FALLO: \"{}\" -> CORRECCION QUE FUNCIONO: {} (score {:.2} -> {:.2}{})",
                l.phase,
                l.style,
                l.failing_symptom,
                diff_str,
                l.initial_score,
                l.resulting_score,
                if l.passed_si { ", SI" } else { "" }
            ));
        }
        lines.join("\n")
    }
}

/// Computes a compact recursive JSON diff `{ key: { "from": old, "to": new } }` capturing
/// every parameter mutated between a failing attempt and the improved attempt.
pub fn compute_json_param_diff(before: &Value, after: &Value) -> Value {
    match (before, after) {
        (Value::Object(b), Value::Object(a)) => {
            let mut diff = Map::new();
            for (k, av) in a {
                match b.get(k) {
                    Some(bv) if bv == av => {}
                    Some(bv) if bv.is_object() && av.is_object() => {
                        let sub = compute_json_param_diff(bv, av);
                        if sub.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
                            diff.insert(k.clone(), sub);
                        }
                    }
                    Some(bv) => {
                        let mut pair = Map::new();
                        pair.insert("from".to_string(), bv.clone());
                        pair.insert("to".to_string(), av.clone());
                        diff.insert(k.clone(), Value::Object(pair));
                    }
                    None => {
                        let mut pair = Map::new();
                        pair.insert("from".to_string(), Value::Null);
                        pair.insert("to".to_string(), av.clone());
                        diff.insert(k.clone(), Value::Object(pair));
                    }
                }
            }
            Value::Object(diff)
        }
        _ if before != after => {
            let mut pair = Map::new();
            pair.insert("from".to_string(), before.clone());
            pair.insert("to".to_string(), after.clone());
            Value::Object(pair)
        }
        _ => Value::Object(Map::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn persists_and_recovers_verified_failure_to_fix_lessons_in_tempdir() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_art_err_mem_{nanos}"));
        let path = dir.join("art_error_memory.json");

        let mut mem = ArtErrorMemory::open(&path).unwrap();

        let before = json!({"jaw_width": 0.72, "chin_sharpness": 0.78});
        let after = json!({"jaw_width": 0.92, "chin_sharpness": 0.35});

        // NO -> NO with tiny gain (+0.05 < 0.15) must NOT be persisted
        let ignored = mem
            .record_if_improved(
                "fase_1_anatomia",
                "semi_realistic_pbr",
                "mandibula triangular",
                &before,
                &after,
                BinaryVerdict::No,
                0.40,
                BinaryVerdict::No,
                0.45,
            )
            .unwrap();
        assert!(ignored.is_none());

        // NO -> SI must be persisted atomically with exact param_diff
        let saved = mem
            .record_if_improved(
                "fase_1_anatomia",
                "semi_realistic_pbr",
                "mandibula triangular",
                &before,
                &after,
                BinaryVerdict::No,
                0.42,
                BinaryVerdict::Si,
                0.81,
            )
            .unwrap();
        assert!(saved.is_some());
        assert!(path.is_file());

        // Also accepts NO -> NO when quality jump >= 0.15
        let jumped = mem
            .record_if_improved(
                "fase_2_cabello",
                "semi_realistic_pbr",
                "cabello efecto latex demasiado brillante",
                &json!({"roughness": 0.25, "strand_count": 12}),
                &json!({"roughness": 0.54, "strand_count": 22}),
                BinaryVerdict::No,
                0.35,
                BinaryVerdict::No,
                0.53,
            )
            .unwrap();
        assert!(jumped.is_some());

        // Reload from disk and verify recovery + prompt injection
        let reloaded = ArtErrorMemory::open(&path).unwrap();
        assert_eq!(reloaded.doc.lessons.len(), 2);
        let prompt = reloaded.format_lessons_for_prompt(
            Some("fase_1_anatomia"),
            Some("semi_realistic_pbr"),
            4,
        );
        assert!(prompt.contains("mandibula triangular"));
        assert!(prompt.contains("jaw_width"));
        assert!(prompt.contains("0.92"));

        let _ = fs::remove_dir_all(&dir);
    }
}

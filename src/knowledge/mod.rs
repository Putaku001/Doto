pub mod cleaner;

use crate::brain::guardrail::check_json_no_python;
use crate::brain::json_tolerant::{
    clean_corrupted_text_item, deserialize_hotkeys_or_vec, deserialize_string_or_vec,
};
use crate::brain::planner::{normalize_spanish, PlannedTopic};
use crate::hands::bridge::BridgeToolCall;
use crate::hands::GuiAction;
use crate::learning::sources::is_subtopic_relevant;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Strict v2 cap on newly discovered subtopics per topic area to prevent unbounded queue explosion.
pub const MAX_DISCOVERED_SUBTOPICS_PER_TOPIC: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuiWorkflowStep {
    pub step_number: usize,
    pub blender_mode: String,
    pub action_description: String,
    #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
    pub shortcuts: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
    pub ui_controls: Vec<String>,
    #[serde(default)]
    pub executable_actions: Vec<GuiAction>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MistakeAndFix {
    pub mistake: String,
    pub visual_symptom: String,
    pub manual_fix: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeCard {
    pub id: String,
    pub subtopic: String,
    pub source_id: String,
    pub source_url_or_path: String,
    pub source_kind: String,
    pub created_at: String,
    pub verified_in_blender: bool,
    pub conceptual_reasoning: String,
    pub gui_workflow: Vec<GuiWorkflowStep>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub visual_checks: Vec<String>,
    pub common_mistakes_and_fixes: Vec<MistakeAndFix>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub discovered_subtopics: Vec<String>,
    #[serde(default)]
    pub verified_recipe: Vec<BridgeToolCall>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsultedSource {
    pub source_id: String,
    pub url_or_path: String,
    pub title: String,
    pub kind: String,
    pub studied_at: String,
    pub images_analyzed: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PracticeResult {
    pub timestamp: String,
    pub card_id: String,
    pub subtopic: String,
    pub score: f32,
    pub approved: bool,
    pub attempts: usize,
    pub observed_changes: String,
    pub defects: Vec<String>,
    pub manual_fix_applied: Option<String>,
    pub pixel_change_ratio: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProgressEventKind {
    StudyAbsorbed,
    SubtopicsDiscovered,
    PracticePassed,
    PracticeFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub timestamp: String,
    pub kind: ProgressEventKind,
    pub before_pct: f64,
    pub after_pct: f64,
    pub delta_pct: f64,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopicKnowledge {
    pub id: String,
    pub name: String,
    pub description: String,
    pub mastery_pct: f64,
    pub base_scope_units: f64,
    pub verified_concept_units: f64,
    pub verified_image_units: f64,
    pub verified_practice_units: f64,
    pub visual_penalty_units: f64,
    #[serde(default)]
    pub discovered_subtopics: Vec<String>,
    #[serde(default)]
    pub pending_subtopics: Vec<String>,
    #[serde(default)]
    pub completed_subtopics: Vec<String>,
    #[serde(default)]
    pub progress_history: Vec<ProgressEvent>,
    #[serde(default)]
    pub cards: Vec<KnowledgeCard>,
    #[serde(default)]
    pub sources_consulted: Vec<ConsultedSource>,
    #[serde(default)]
    pub practice_results: Vec<PracticeResult>,
}

impl TopicKnowledge {
    pub fn new(id: &str, name: &str, description: &str, seed_subtopics: &[String]) -> Self {
        let base_scope = (seed_subtopics.len() as f64).max(3.0);
        Self {
            id: id.to_string(),
            name: name.to_string(),
            description: description.to_string(),
            mastery_pct: 0.0,
            base_scope_units: base_scope,
            verified_concept_units: 0.0,
            verified_image_units: 0.0,
            verified_practice_units: 0.0,
            visual_penalty_units: 0.0,
            discovered_subtopics: Vec::new(),
            pending_subtopics: seed_subtopics.to_vec(),
            completed_subtopics: Vec::new(),
            progress_history: Vec::new(),
            cards: Vec::new(),
            sources_consulted: Vec::new(),
            practice_results: Vec::new(),
        }
    }

    /// Real dynamic mastery percentage (`0.0..=100.0`):
    /// - Caps each competency pillar independently (`concept <= 40%`, `images <= 15%`, `practice <= 45%` of scope)
    ///   so reading alone cannot inflate to 100%, and failing a practice ALWAYS drops mastery even from 100.0%.
    pub fn compute_mastery_pct(&self) -> f64 {
        let scope = (self.base_scope_units + self.discovered_subtopics.len() as f64).max(3.0);
        let concept_part = self.verified_concept_units.min(scope * 0.40);
        let image_part = self.verified_image_units.min(scope * 0.15);
        let practice_part = self.verified_practice_units.min(scope * 0.45);
        let earned = (concept_part + image_part + practice_part - self.visual_penalty_units).max(0.0);
        let raw = ((earned / scope) * 100.0).clamp(0.0, 100.0);
        (raw * 10.0).round() / 10.0
    }

    pub fn recalculate_and_record(&mut self, kind: ProgressEventKind, reason: impl Into<String>) -> (f64, f64) {
        let before = self.mastery_pct;
        let after = self.compute_mastery_pct();
        self.mastery_pct = after;
        let delta = ((after - before) * 10.0).round() / 10.0;
        self.progress_history.push(ProgressEvent {
            timestamp: Utc::now().to_rfc3339(),
            kind,
            before_pct: before,
            after_pct: after,
            delta_pct: delta,
            reason: reason.into(),
        });
        (before, after)
    }

    pub fn has_subtopic(&self, candidate: &str) -> bool {
        let needle = normalize_spanish(candidate.trim());
        if needle.is_empty() {
            return true;
        }
        self.discovered_subtopics
            .iter()
            .chain(self.pending_subtopics.iter())
            .chain(self.completed_subtopics.iter())
            .any(|existing| normalize_spanish(existing.trim()) == needle)
    }

    pub fn next_subtopic(&self) -> String {
        self.pending_subtopics
            .first()
            .cloned()
            .or_else(|| self.discovered_subtopics.last().cloned())
            .unwrap_or_else(|| self.name.clone())
    }

    /// Moves the front pending subtopic to the end of the queue after a skipped/failed attempt
    /// so the overnight loop immediately moves on to the next subtopic without getting stuck.
    pub fn rotate_pending_subtopic(&mut self) {
        if self.pending_subtopics.len() > 1 {
            let skipped = self.pending_subtopics.remove(0);
            self.pending_subtopics.push(skipped);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeDocument {
    pub schema_version: String,
    pub session_started_at: String,
    pub last_updated_at: String,
    pub active_goal: Option<String>,
    pub total_sources_studied: u64,
    pub total_images_seen: u64,
    pub total_gui_practices: u64,
    pub overall_mastery_pct: f64,
    pub topics: BTreeMap<String, TopicKnowledge>,
}

impl Default for KnowledgeDocument {
    fn default() -> Self {
        let now = Utc::now().to_rfc3339();
        Self {
            schema_version: "1.0".to_string(),
            session_started_at: now.clone(),
            last_updated_at: now,
            active_goal: None,
            total_sources_studied: 0,
            total_images_seen: 0,
            total_gui_practices: 0,
            overall_mastery_pct: 0.0,
            topics: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeenSourceEntry {
    pub url_or_path: String,
    pub topic_id: String,
    pub kind: String,
    pub studied_at: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SeenSourcesIndex {
    pub sources: BTreeMap<String, SeenSourceEntry>,
}

#[derive(Debug, Clone)]
pub struct StudyDelta {
    pub before_pct: f64,
    pub after_study_pct: f64,
    pub after_discovery_pct: f64,
    pub new_subtopics: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PracticeDelta {
    pub before_pct: f64,
    pub after_pct: f64,
}

#[derive(Debug, Clone)]
pub struct KnowledgeStore {
    knowledge_path: PathBuf,
    seen_path: PathBuf,
    pub doc: KnowledgeDocument,
    pub seen: SeenSourcesIndex,
}

impl KnowledgeStore {
    pub fn default_paths() -> (PathBuf, PathBuf) {
        let dir = PathBuf::from("knowledge");
        (dir.join("doto_knowledge.json"), dir.join("seen_sources.json"))
    }

    pub fn load_or_create(knowledge_path: PathBuf, seen_path: PathBuf) -> Result<Self, String> {
        let doc = if knowledge_path.is_file() {
            let raw = fs::read_to_string(&knowledge_path).map_err(|e| {
                format!(
                    "Error leyendo '{}': {e}",
                    knowledge_path.display()
                )
            })?;
            serde_json::from_str::<KnowledgeDocument>(&raw).map_err(|e| {
                format!(
                    "Archivo '{}' corrupto o JSON invalido: {e}",
                    knowledge_path.display()
                )
            })?
        } else {
            KnowledgeDocument::default()
        };

        let seen = if seen_path.is_file() {
            let raw = fs::read_to_string(&seen_path).unwrap_or_default();
            serde_json::from_str::<SeenSourcesIndex>(&raw).unwrap_or_default()
        } else {
            SeenSourcesIndex::default()
        };

        Ok(Self {
            knowledge_path,
            seen_path,
            doc,
            seen,
        })
    }

    pub fn open_default() -> Result<Self, String> {
        let (k, s) = Self::default_paths();
        Self::load_or_create(k, s)
    }

    pub fn knowledge_path(&self) -> &Path {
        &self.knowledge_path
    }

    pub fn set_active_goal(&mut self, goal: &str) {
        self.doc.active_goal = Some(goal.to_string());
        self.doc.last_updated_at = Utc::now().to_rfc3339();
    }

    pub fn ensure_topic(&mut self, topic: &PlannedTopic) {
        self.doc
            .topics
            .entry(topic.id.clone())
            .or_insert_with(|| {
                TopicKnowledge::new(
                    &topic.id,
                    &topic.name,
                    &topic.description,
                    &topic.subtopics,
                )
            });
        self.refresh_overall_mastery();
    }

    pub fn rotate_topic_subtopic(&mut self, topic_id: &str) {
        if let Some(topic) = self.doc.topics.get_mut(topic_id) {
            topic.rotate_pending_subtopic();
        }
    }

    pub fn is_source_seen(&self, source_id: &str) -> bool {
        self.seen.sources.contains_key(source_id)
    }

    pub fn mark_source_seen(
        &mut self,
        source_id: &str,
        url_or_path: &str,
        topic_id: &str,
        kind: &str,
    ) {
        self.seen.sources.insert(
            source_id.to_string(),
            SeenSourceEntry {
                url_or_path: url_or_path.to_string(),
                topic_id: topic_id.to_string(),
                kind: kind.to_string(),
                studied_at: Utc::now().to_rfc3339(),
            },
        );
    }

    /// Absorbs a studied KnowledgeCard (raising mastery from concepts + images),
    /// then enqueues any newly discovered subtopics (lowering mastery as scope grows).
    pub fn record_study_card(
        &mut self,
        topic_id: &str,
        card: KnowledgeCard,
        source_title: &str,
        images_analyzed: usize,
    ) -> Result<StudyDelta, String> {
        let Some(topic) = self.doc.topics.get_mut(topic_id) else {
            return Err(format!("Tema '{topic_id}' no existe en KnowledgeStore."));
        };

        let before_pct = topic.mastery_pct;
        let subtopic_label = card.subtopic.clone();
        let discovered_raw = card.discovered_subtopics.clone();

        // 1. Absorb verified concept + visual diagram credit
        topic.verified_concept_units += 0.48;
        let img_credit = (images_analyzed.min(3) as f64) * 0.16;
        topic.verified_image_units += img_credit;

        topic.sources_consulted.push(ConsultedSource {
            source_id: card.source_id.clone(),
            url_or_path: card.source_url_or_path.clone(),
            title: source_title.to_string(),
            kind: card.source_kind.clone(),
            studied_at: Utc::now().to_rfc3339(),
            images_analyzed,
        });

        let (_, after_study_pct) = topic.recalculate_and_record(
            ProgressEventKind::StudyAbsorbed,
            format!(
                "Estudio absorbido: '{}' ({}, {} imagenes)",
                subtopic_label, card.source_kind, images_analyzed
            ),
        );

        // 2. Dynamic discovery with strict v2 cap (max 4 relevant subtopics per topic area)
        let mut newly_added = Vec::new();
        for candidate in discovered_raw {
            if topic.discovered_subtopics.len() >= MAX_DISCOVERED_SUBTOPICS_PER_TOPIC {
                break;
            }
            let Some(cleaned) = clean_corrupted_text_item(&candidate) else {
                continue;
            };
            if !is_subtopic_relevant(topic_id, &cleaned) {
                continue;
            }
            if !topic.has_subtopic(&cleaned) {
                topic.discovered_subtopics.push(cleaned.clone());
                topic.pending_subtopics.push(cleaned.clone());
                newly_added.push(cleaned);
            }
        }

        let after_discovery_pct = if !newly_added.is_empty() {
            let (_, after_disc) = topic.recalculate_and_record(
                ProgressEventKind::SubtopicsDiscovered,
                format!(
                    "+{} subtemas nuevos descubiertos ({})",
                    newly_added.len(),
                    newly_added.join(", ")
                ),
            );
            after_disc
        } else {
            after_study_pct
        };

        topic.cards.push(card.clone());

        self.doc.total_sources_studied += 1;
        self.doc.total_images_seen += images_analyzed as u64;
        self.mark_source_seen(
            &card.source_id,
            &card.source_url_or_path,
            topic_id,
            &card.source_kind,
        );
        self.refresh_overall_mastery();
        self.save_atomic()?;

        Ok(StudyDelta {
            before_pct,
            after_study_pct,
            after_discovery_pct,
            new_subtopics: newly_added,
        })
    }

    /// Records the result of a hands-on Blender GUI practice validated by Eyes.
    /// Approved practices raise mastery and clear penalties; failed practices apply a temporary penalty that lowers mastery.
    pub fn record_practice_result(
        &mut self,
        topic_id: &str,
        result: PracticeResult,
    ) -> Result<PracticeDelta, String> {
        let Some(topic) = self.doc.topics.get_mut(topic_id) else {
            return Err(format!("Tema '{topic_id}' no existe en KnowledgeStore."));
        };

        let (before_pct, after_pct) = if result.approved {
            // Mark matching card verified
            if let Some(card) = topic.cards.iter_mut().find(|c| c.id == result.card_id) {
                card.verified_in_blender = true;
            }
            // Clear prior visual penalty and award verified GUI mastery
            topic.visual_penalty_units = (topic.visual_penalty_units - 0.35).max(0.0);
            topic.verified_practice_units += 0.60 * (result.score as f64).clamp(0.1, 1.0);

            // Move subtopic from pending to completed
            let target_norm = normalize_spanish(&result.subtopic);
            if let Some(pos) = topic
                .pending_subtopics
                .iter()
                .position(|s| normalize_spanish(s) == target_norm)
            {
                let done = topic.pending_subtopics.remove(pos);
                if !topic
                    .completed_subtopics
                    .iter()
                    .any(|s| normalize_spanish(s) == target_norm)
                {
                    topic.completed_subtopics.push(done);
                }
            }

            topic.recalculate_and_record(
                ProgressEventKind::PracticePassed,
                format!(
                    "Ojos OK en Blender (validacion visual {:.2}) para '{}'",
                    result.score, result.subtopic
                ),
            )
        } else {
            // Apply temporary visual penalty until corrected
            let scope = (topic.base_scope_units + topic.discovered_subtopics.len() as f64).max(3.0);
            topic.visual_penalty_units = (topic.visual_penalty_units + 0.30).min(scope * 0.45);
            let defect_msg = result
                .defects
                .first()
                .cloned()
                .unwrap_or_else(|| "defecto visual en viewport".to_string());
            topic.recalculate_and_record(
                ProgressEventKind::PracticeFailed,
                format!(
                    "Ojos detectaron error visual ({:.2}): {}",
                    result.score, defect_msg
                ),
            )
        };

        topic.practice_results.push(result);
        self.doc.total_gui_practices += 1;
        self.refresh_overall_mastery();
        self.save_atomic()?;

        Ok(PracticeDelta {
            before_pct,
            after_pct,
        })
    }

    /// Feeds a verified technique/lesson from an autonomous character project back into `doto_knowledge.json`.
    pub fn record_project_lesson(
        &mut self,
        topic_id: &str,
        subtopic: &str,
        reasoning: &str,
        recipe: Vec<BridgeToolCall>,
    ) -> Result<(), String> {
        if !self.doc.topics.contains_key(topic_id) {
            self.doc.topics.insert(
                topic_id.to_string(),
                TopicKnowledge::new(
                    topic_id,
                    topic_id,
                    "Tecnicas verificadas desde proyectos autonomos 3D",
                    &[subtopic.to_string()],
                ),
            );
        }
        let card = KnowledgeCard {
            id: format!("lesson_{}_{}", topic_id, Utc::now().timestamp_millis()),
            subtopic: subtopic.to_string(),
            source_id: format!("project_lesson:{topic_id}:{subtopic}"),
            source_url_or_path: "proyecto_autonomo_v3".to_string(),
            source_kind: "project_verified".to_string(),
            created_at: Utc::now().to_rfc3339(),
            verified_in_blender: true,
            conceptual_reasoning: reasoning.to_string(),
            gui_workflow: vec![],
            visual_checks: vec![format!("Aprobacion binaria SI en viewport para '{subtopic}'")],
            common_mistakes_and_fixes: vec![],
            discovered_subtopics: vec![],
            verified_recipe: recipe,
        };
        if let Some(topic) = self.doc.topics.get_mut(topic_id) {
            topic.cards.push(card);
            topic.verified_practice_units += 0.45;
            topic.visual_penalty_units = (topic.visual_penalty_units - 0.25).max(0.0);
            topic.recalculate_and_record(
                ProgressEventKind::PracticePassed,
                format!("Leccion verificada en proyecto 3D: '{subtopic}'"),
            );
        }
        self.refresh_overall_mastery();
        self.save_atomic()
    }

    pub fn refresh_overall_mastery(&mut self) {
        if self.doc.topics.is_empty() {
            self.doc.overall_mastery_pct = 0.0;
        } else {
            let sum: f64 = self.doc.topics.values().map(|t| t.mastery_pct).sum();
            let avg = sum / self.doc.topics.len() as f64;
            self.doc.overall_mastery_pct = (avg * 10.0).round() / 10.0;
        }
        self.doc.last_updated_at = Utc::now().to_rfc3339();
    }

    /// Atomically persists both `doto_knowledge.json` and `seen_sources.json` via `.tmp` + flush + rename.
    /// Also re-runs the anti-Python guardrail before committing to disk.
    pub fn save_atomic(&self) -> Result<(), String> {
        let json_val = serde_json::to_value(&self.doc)
            .map_err(|e| format!("Error serializando conocimiento a JSON: {e}"))?;
        check_json_no_python(&json_val).map_err(|v| {
            format!("Bloqueado guardado de conocimiento por guardrail anti-Python: {v}")
        })?;

        write_json_atomic(&self.knowledge_path, &self.doc)?;
        write_json_atomic(&self.seen_path, &self.seen)?;
        Ok(())
    }
}

pub fn write_json_atomic<T: Serialize>(target: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "No se pudo crear carpeta '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }

    // Strict v3.5.4 corruption guard: if existing target JSON on disk is corrupted, quarantine it
    // immutably (`<target>.corrupt.<ts>`) and NEVER overwrite target or its `.bak` backup!
    if target.is_file() {
        if let Ok(existing_raw) = fs::read_to_string(target) {
            if !existing_raw.trim().is_empty()
                && serde_json::from_str::<serde_json::Value>(&existing_raw).is_err()
            {
                let q = crate::core::mind::causal_graph::quarantine_corrupted_file(target).ok();
                crate::core::logger::log_error(
                    "knowledge",
                    &format!(
                        "JSON local corrupto en '{}' -> cuarentena={:?}; .bak y archivo preservados",
                        target.display(),
                        q.as_ref().map(|p| p.display().to_string())
                    ),
                );
                return Err(format!(
                    "No-Clobber Guard (LocalCorrupted): '{}' contiene JSON corrupto; preservado en cuarentena y .bak intacto.",
                    target.display()
                ));
            }
        }
    }

    let tmp_path = target.with_extension("json.tmp");
    let serialized = serde_json::to_string_pretty(value)
        .map_err(|e| format!("Error formateando JSON para '{}': {e}", target.display()))?;

    let mut file = File::create(&tmp_path).map_err(|e| {
        format!(
            "No se pudo crear archivo temporal '{}': {e}",
            tmp_path.display()
        )
    })?;
    file.write_all(serialized.as_bytes()).map_err(|e| {
        format!(
            "Error escribiendo archivo temporal '{}': {e}",
            tmp_path.display()
        )
    })?;
    file.sync_all().map_err(|e| {
        format!(
            "Error sincronizando disco en '{}': {e}",
            tmp_path.display()
        )
    })?;
    drop(file);

    // Generate automatic `.bak` backup before replacing an existing non-empty knowledge file
    if target.is_file() {
        if let Ok(meta) = fs::metadata(target) {
            if meta.len() > 2 {
                let mut bak_os = target.as_os_str().to_os_string();
                bak_os.push(".bak");
                let bak_path = PathBuf::from(bak_os);
                let _ = fs::copy(target, &bak_path);
            }
        }
    }

    fs::rename(&tmp_path, target).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "Error renombrando atomicamente '{}' -> '{}': {e}",
            tmp_path.display(),
            target.display()
        )
    })?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_store(tag: &str) -> (KnowledgeStore, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_know_{tag}_{nanos}"));
        let store = KnowledgeStore::load_or_create(
            dir.join("doto_knowledge.json"),
            dir.join("seen_sources.json"),
        )
        .unwrap();
        (store, dir)
    }

    fn sample_topic() -> PlannedTopic {
        PlannedTopic {
            id: "vertices".to_string(),
            name: "Vertices".to_string(),
            description: "Modelado manual en Edit Mode".to_string(),
            subtopics: vec![
                "seleccion".to_string(),
                "extrusion".to_string(),
                "merge".to_string(),
            ],
            search_queries: vec![],
            video_queries: vec![],
            seed_urls: vec![],
            practice_goal: "Extrusion con E y Ctrl+R".to_string(),
        }
    }

    fn sample_card(discovered: Vec<String>) -> KnowledgeCard {
        KnowledgeCard {
            id: "card_1".to_string(),
            subtopic: "extrusion".to_string(),
            source_id: "web_doc_1".to_string(),
            source_url_or_path: "https://docs.blender.org/manual/en/latest/modeling/meshes/editing/mesh/extrude.html".to_string(),
            source_kind: "web".to_string(),
            created_at: Utc::now().to_rfc3339(),
            verified_in_blender: false,
            conceptual_reasoning: "La extrusion crea nueva geometria conectada conservando el flujo de quads.".to_string(),
            gui_workflow: vec![GuiWorkflowStep {
                step_number: 1,
                blender_mode: "Edit Mode".to_string(),
                action_description: "Pulsa Tab, selecciona una cara y pulsa E seguido de Z.".to_string(),
                shortcuts: vec!["Tab".to_string(), "E".to_string(), "Z".to_string()],
                ui_controls: vec!["3D Viewport".to_string()],
                executable_actions: vec![],
            }],
            visual_checks: vec!["La cara extruida sobresale limpiamente en eje Z.".to_string()],
            common_mistakes_and_fixes: vec![MistakeAndFix {
                mistake: "Cancelar extrusion con clic derecho dejando vertices duplicados".to_string(),
                visual_symptom: "Sombreado negro o caras solapadas".to_string(),
                manual_fix: "Seleccionar todo con A y ejecutar M > By Distance".to_string(),
            }],
            discovered_subtopics: discovered,
            verified_recipe: vec![],
        }
    }

    #[test]
    fn mastery_rises_on_study_and_validation_and_drops_on_discovery_or_failure() {
        let (mut store, dir) = temp_store("dynamic_pct");
        store.ensure_topic(&sample_topic());

        // 1. Study raises mastery, then discovering +2 new subtopics lowers it!
        let study = store
            .record_study_card(
                "vertices",
                sample_card(vec![
                    "edge loops concentricos".to_string(),
                    "poles de 5 aristas".to_string(),
                ]),
                "Blender Manual Extrude",
                2,
            )
            .unwrap();
        assert!(
            study.after_study_pct > study.before_pct,
            "Study must raise mastery: before={} after={}",
            study.before_pct,
            study.after_study_pct
        );
        assert!(
            study.after_discovery_pct < study.after_study_pct,
            "Discovering new subtopics must lower mastery: study={} disc={}",
            study.after_study_pct,
            study.after_discovery_pct
        );

        // 2. Approved visual validation in Blender raises mastery!
        let pass = store
            .record_practice_result(
                "vertices",
                PracticeResult {
                    timestamp: Utc::now().to_rfc3339(),
                    card_id: "card_1".to_string(),
                    subtopic: "extrusion".to_string(),
                    score: 0.85,
                    approved: true,
                    attempts: 1,
                    observed_changes: "Cara extruida correctamente en eje Z".to_string(),
                    defects: vec![],
                    manual_fix_applied: None,
                    pixel_change_ratio: 0.14,
                },
            )
            .unwrap();
        assert!(
            pass.after_pct > pass.before_pct,
            "Passing practice must raise mastery: before={} after={}",
            pass.before_pct,
            pass.after_pct
        );

        // 3. Failing visual validation lowers mastery!
        let fail = store
            .record_practice_result(
                "vertices",
                PracticeResult {
                    timestamp: Utc::now().to_rfc3339(),
                    card_id: "card_1".to_string(),
                    subtopic: "edge loops concentricos".to_string(),
                    score: 0.25,
                    approved: false,
                    attempts: 2,
                    observed_changes: "Sin loop cut visible".to_string(),
                    defects: vec!["Falta corte Ctrl+R".to_string()],
                    manual_fix_applied: Some("Centrar cursor sobre la arista antes de Ctrl+R".to_string()),
                    pixel_change_ratio: 0.002,
                },
            )
            .unwrap();
        assert!(
            fail.after_pct < fail.before_pct,
            "Failing visual validation must lower mastery: before={} after={}",
            fail.before_pct,
            fail.after_pct
        );

        // 4. Reload from disk confirms atomic JSON persistence & history
        let reloaded = KnowledgeStore::load_or_create(
            dir.join("doto_knowledge.json"),
            dir.join("seen_sources.json"),
        )
        .unwrap();
        let topic = &reloaded.doc.topics["vertices"];
        assert_eq!(topic.progress_history.len(), 4);
        assert!(reloaded.is_source_seen("web_doc_1"));
        assert!(!dir.join("doto_knowledge.json.tmp").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_save_blocks_any_python_contamination() {
        let (mut store, dir) = temp_store("guardrail_save");
        store.ensure_topic(&sample_topic());
        let mut bad_card = sample_card(vec![]);
        bad_card.conceptual_reasoning = "Ejecuta import bpy y bpy.ops.mesh.extrude()".to_string();
        let res = store.record_study_card("vertices", bad_card, "Bad", 0);
        assert!(res.is_err());
        assert!(!dir.join("doto_knowledge.json").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn enforces_max_four_relevant_discovered_subtopics_per_topic() {
        let (mut store, dir) = temp_store("subtopic_cap");
        store.ensure_topic(&sample_topic());

        let many = vec![
            "bevel en aristas duras".to_string(),
            "inset para ventanas de malla".to_string(),
            "edge loops de soporte".to_string(),
            "poles de 5 aristas".to_string(),
            "subtema cinco que debe ignorarse".to_string(),
            "Graph Editor keyframes irrelevante".to_string(),
            "common_mistakes_and_fixes [{".to_string(),
        ];
        let delta = store
            .record_study_card("vertices", sample_card(many), "Blender Manual", 1)
            .unwrap();

        assert_eq!(delta.new_subtopics.len(), MAX_DISCOVERED_SUBTOPICS_PER_TOPIC);
        assert_eq!(
            store.doc.topics["vertices"].discovered_subtopics.len(),
            MAX_DISCOVERED_SUBTOPICS_PER_TOPIC
        );

        // Second card with more subtopics must NOT exceed cap of 4
        let mut card2 = sample_card(vec!["otro subtema extra".to_string()]);
        card2.id = "card_2".to_string();
        card2.source_id = "web_doc_2".to_string();
        let delta2 = store
            .record_study_card("vertices", card2, "Blender Manual 2", 0)
            .unwrap();
        assert!(delta2.new_subtopics.is_empty());
        assert_eq!(
            store.doc.topics["vertices"].discovered_subtopics.len(),
            MAX_DISCOVERED_SUBTOPICS_PER_TOPIC
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mastery_drops_from_100_percent_when_a_practice_fails() {
        let (mut store, dir) = temp_store("drop_from_100");
        store.ensure_topic(&sample_topic());

        // Saturate all 3 pillars beyond scope to hit 100.0%
        {
            let t = store.doc.topics.get_mut("vertices").unwrap();
            t.verified_concept_units = 20.0;
            t.verified_image_units = 10.0;
            t.verified_practice_units = 20.0;
            t.visual_penalty_units = 0.0;
            t.mastery_pct = t.compute_mastery_pct();
            assert!((t.mastery_pct - 100.0).abs() < 1e-5);
        }

        // Now fail a practice -> MUST genuinely drop below 100.0%!
        let fail = store
            .record_practice_result(
                "vertices",
                PracticeResult {
                    timestamp: Utc::now().to_rfc3339(),
                    card_id: "card_x".to_string(),
                    subtopic: "extrusion".to_string(),
                    score: 0.20,
                    approved: false,
                    attempts: 1,
                    observed_changes: "Sin cambio".to_string(),
                    defects: vec!["Fallo validacion".to_string()],
                    manual_fix_applied: None,
                    pixel_change_ratio: 0.01,
                },
            )
            .unwrap();

        assert!(
            fail.after_pct < 100.0,
            "Mastery must drop from 100% on failure! before={} after={}",
            fail.before_pct,
            fail.after_pct
        );
        assert!(fail.after_pct < fail.before_pct);

        let _ = fs::remove_dir_all(&dir);
    }
}

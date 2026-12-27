//! **Deterministic Rust Causal Mind — 0% Black Box (`causal_graph.rs`)**
//!
//! Replaces opaque LLM text generation with an auditable, human-readable JSONL causal graph.
//! Every piece of knowledge is stored as an inspectable `ConceptNode` recording:
//! - What precondition was observed
//! - Which concrete action sequence was hypothesized / executed
//! - What outcome was expected vs. what real evidence was measured
//! - Exact `success_count`, `fail_count`, `mastery_score (0.0..=1.0)`, `source_video`, `node_id`, `updated_at`.

use crate::core::senses::SensoryEvent;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum MasteryTrend {
    Up,
    Down,
    Stable,
}

impl MasteryTrend {
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Up => "↑",
            Self::Down => "↓",
            Self::Stable => "•",
        }
    }
}

/// Auditable atomic unit of causal knowledge stored 1-per-line in JSONL shards.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptNode {
    pub id: String,
    pub topic: String,
    pub subtopic: String,
    pub precondition: String,
    pub action_sequence: Vec<String>,
    pub expected_outcome: String,
    pub measured_evidence: Vec<String>,
    pub success_count: u32,
    pub fail_count: u32,
    /// Calibrated empirical mastery in `[0.0, 1.0]`.
    pub mastery_score: f32,
    pub source_video: String,
    pub node_id: String,
    pub updated_at: String,
}

impl ConceptNode {
    /// Stable deterministic key used across all multi-node shards so identical concepts merge cleanly.
    pub fn stable_id(
        topic: &str,
        subtopic: &str,
        precondition: &str,
        action_sequence: &[String],
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(normalize_key(topic).as_bytes());
        hasher.update(b"|");
        hasher.update(normalize_key(subtopic).as_bytes());
        hasher.update(b"|");
        hasher.update(normalize_key(precondition).as_bytes());
        hasher.update(b"|");
        for step in action_sequence {
            hasher.update(normalize_key(step).as_bytes());
            hasher.update(b";");
        }
        let digest = hasher.finalize();
        let hex: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
        format!("cn_{hex}")
    }

    pub fn new_hypothesis(
        topic: impl Into<String>,
        subtopic: impl Into<String>,
        precondition: impl Into<String>,
        action_sequence: Vec<String>,
        expected_outcome: impl Into<String>,
        source_video: impl Into<String>,
        node_id: impl Into<String>,
    ) -> Self {
        let topic = topic.into().trim().to_string();
        let subtopic = subtopic.into().trim().to_string();
        let precondition = precondition.into().trim().to_string();
        let expected_outcome = expected_outcome.into().trim().to_string();
        let id = Self::stable_id(&topic, &subtopic, &precondition, &action_sequence);
        Self {
            id,
            topic,
            subtopic,
            precondition,
            action_sequence,
            expected_outcome,
            measured_evidence: Vec::new(),
            success_count: 0,
            fail_count: 0,
            // New unverified hypothesis starts low until real practice verifies it
            mastery_score: 0.15,
            source_video: source_video.into(),
            node_id: node_id.into(),
            updated_at: Utc::now().to_rfc3339(),
        }
    }

    pub fn accuracy_rate(&self) -> f32 {
        let total = self.success_count + self.fail_count;
        if total == 0 {
            0.0
        } else {
            self.success_count as f32 / total as f32
        }
    }
}

#[derive(Debug, Clone)]
pub struct PracticeUpdate {
    pub concept_id: String,
    pub topic: String,
    pub subtopic: String,
    pub before_score: f32,
    pub after_score: f32,
    pub trend: MasteryTrend,
    pub needs_refocus: bool,
}

#[derive(Debug, Clone)]
pub struct SubtopicProgress {
    pub subtopic: String,
    pub mastery_pct: f32,
    pub concept_count: usize,
    pub successes: u32,
    pub failures: u32,
    pub trend: MasteryTrend,
}

#[derive(Debug, Clone)]
pub struct TopicProgress {
    pub topic: String,
    pub overall_pct: f32,
    pub trend: MasteryTrend,
    pub subtopics: Vec<SubtopicProgress>,
}

#[derive(Debug, Clone, Default)]
pub struct ShardMergeReport {
    pub inserted: usize,
    pub updated: usize,
    pub skipped_duplicates: usize,
    pub malformed_lines: usize,
}

/// Transparent, deterministic causal memory graph backed by human-readable JSONL.
#[derive(Debug, Clone, Default)]
pub struct CausalGraph {
    pub nodes: BTreeMap<String, ConceptNode>,
    /// Tracks last observed trend per `(topic_key, subtopic_key)` for live dashboard arrows (`↑`/`↓`/`•`).
    subtopic_trends: BTreeMap<(String, String), MasteryTrend>,
    topic_trends: BTreeMap<String, MasteryTrend>,
}

impl CausalGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inserts or merges a hypothesis node without losing existing measured evidence.
    pub fn upsert_concept(&mut self, node: ConceptNode) -> String {
        let id = node.id.clone();
        if let Some(existing) = self.nodes.get_mut(&id) {
            merge_concept_in_place(existing, &node);
        } else {
            self.nodes.insert(id.clone(), node);
        }
        id
    }

    /// Deterministically extracts causal hypotheses (`Si hago X en A -> ocurre B`) from raw GPU
    /// `SensoryEvent` observations (zero LLM hallucinations).
    pub fn extract_hypotheses_from_events(
        &mut self,
        topic: &str,
        subtopic: &str,
        source_video: &str,
        node_id: &str,
        events: &[SensoryEvent],
    ) -> Vec<String> {
        let mut created_ids = Vec::new();
        for ev in events {
            let has_signal = ev.detected_action.is_some()
                || ev.audio_phrase.is_some()
                || !ev.ocr_tokens.is_empty()
                || ev.visual_diff >= 0.03;
            if !has_signal {
                continue;
            }

            let mut actions = Vec::new();
            if let Some(ref act) = ev.detected_action {
                actions.push(act.clone());
            }
            for tok in &ev.ocr_tokens {
                if actions.len() < 4 && !actions.iter().any(|a| a.eq_ignore_ascii_case(tok)) {
                    actions.push(tok.clone());
                }
            }
            if actions.is_empty() {
                actions.push(format!("observe_state_change(diff={:.2})", ev.visual_diff));
            }

            let precondition = format!(
                "context={}::{}@t={}ms",
                normalize_key(topic),
                normalize_key(subtopic),
                ev.timestamp_ms
            );
            let expected_outcome = if let Some(ref phrase) = ev.audio_phrase {
                format!(
                    "verificar: {} (visual_diff>={:.2})",
                    truncate_str(phrase, 110),
                    ev.visual_diff.max(0.03)
                )
            } else {
                format!(
                    "cambio medible de estado >= {:.2} tras ejecutar {}",
                    ev.visual_diff.max(0.03),
                    actions.join(" -> ")
                )
            };

            let mut concept = ConceptNode::new_hypothesis(
                topic,
                subtopic,
                precondition,
                actions,
                expected_outcome,
                source_video,
                node_id,
            );
            concept.measured_evidence.push(format!(
                "sensory@t={}ms diff={:.3} conf={:.2}",
                ev.timestamp_ms, ev.visual_diff, ev.confidence
            ));
            let id = self.upsert_concept(concept);
            if !created_ids.contains(&id) {
                created_ids.push(id);
            }
        }
        created_ids
    }

    /// Updates `mastery_score` from real practice / verification outcomes:
    /// - Success -> raises `mastery_score` cleanly (`Trend::Up`)
    /// - Failure -> lowers `mastery_score`, logs causal correction, triggers refocus (`Trend::Down`)
    pub fn record_practice_outcome(
        &mut self,
        concept_id: &str,
        succeeded: bool,
        measured_evidence: impl Into<String>,
        correction_note: Option<&str>,
    ) -> Result<PracticeUpdate, String> {
        let Some(node) = self.nodes.get(concept_id) else {
            return Err(format!("ConceptNode '{concept_id}' no existe en CausalGraph"));
        };
        let topic_before = self.topic_mastery_pct(&node.topic);
        let topic_name = node.topic.clone();
        let subtopic_name = node.subtopic.clone();

        let node_mut = self.nodes.get_mut(concept_id).unwrap();
        let before = node_mut.mastery_score;

        if succeeded {
            node_mut.success_count = node_mut.success_count.saturating_add(1);
            // Smooth asymptotic increase + calibrated Bayesian evidence ratio
            let step_gain = ((1.0 - before) * 0.28).max(0.08);
            let bayesian = compute_empirical_mastery(node_mut.success_count, node_mut.fail_count);
            node_mut.mastery_score = (before + step_gain).max(bayesian * 0.85).clamp(0.0, 1.0);
        } else {
            node_mut.fail_count = node_mut.fail_count.saturating_add(1);
            // Real downward penalty on contradiction / failed practice (never stays pinned at 1.0)
            let penalty = (before * 0.30).max(0.12);
            node_mut.mastery_score = (before - penalty).clamp(0.0, 0.90);
        }

        let evidence_str = measured_evidence.into();
        let tag = if succeeded { "OK" } else { "FAIL" };
        let entry = match correction_note {
            Some(fix) if !fix.trim().is_empty() => {
                format!("[{tag}] {evidence_str} | correccion: {}", fix.trim())
            }
            _ => format!("[{tag}] {evidence_str}"),
        };
        if node_mut.measured_evidence.len() >= 24 {
            node_mut.measured_evidence.remove(0);
        }
        node_mut.measured_evidence.push(entry);
        node_mut.updated_at = Utc::now().to_rfc3339();

        let after = node_mut.mastery_score;
        let trend = if after > before + 0.001 {
            MasteryTrend::Up
        } else if after + 0.001 < before {
            MasteryTrend::Down
        } else {
            MasteryTrend::Stable
        };

        self.subtopic_trends.insert(
            (normalize_key(&topic_name), normalize_key(&subtopic_name)),
            trend,
        );

        let topic_after = self.topic_mastery_pct(&topic_name);
        let t_trend = if topic_after > topic_before + 0.05 {
            MasteryTrend::Up
        } else if topic_after + 0.05 < topic_before {
            MasteryTrend::Down
        } else {
            MasteryTrend::Stable
        };
        self.topic_trends.insert(normalize_key(&topic_name), t_trend);

        Ok(PracticeUpdate {
            concept_id: concept_id.to_string(),
            topic: topic_name,
            subtopic: subtopic_name,
            before_score: before,
            after_score: after,
            trend,
            needs_refocus: !succeeded,
        })
    }

    /// Exact average mastery percentage (`0.0..=100.0`) of one `(topic, subtopic)`.
    pub fn subtopic_mastery_pct(&self, topic: &str, subtopic: &str) -> f32 {
        let tk = normalize_key(topic);
        let sk = normalize_key(subtopic);
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for n in self.nodes.values() {
            if normalize_key(&n.topic) == tk && normalize_key(&n.subtopic) == sk {
                sum += n.mastery_score.clamp(0.0, 1.0);
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            ((sum / count as f32) * 100.0).clamp(0.0, 100.0)
        }
    }

    /// Exact weighted average mastery percentage (`0.0..=100.0`) across all subtopics of `topic`.
    /// Each subtopic contributes weighted by its concept count (`max(1)`), matching live learning scope.
    pub fn topic_mastery_pct(&self, topic: &str) -> f32 {
        let tk = normalize_key(topic);
        let mut by_sub: BTreeMap<String, (f32, usize)> = BTreeMap::new();
        for n in self.nodes.values() {
            if normalize_key(&n.topic) == tk {
                let entry = by_sub.entry(normalize_key(&n.subtopic)).or_insert((0.0, 0));
                entry.0 += n.mastery_score.clamp(0.0, 1.0);
                entry.1 += 1;
            }
        }
        if by_sub.is_empty() {
            return 0.0;
        }
        let mut weighted_sum = 0.0f32;
        let mut total_weight = 0.0f32;
        for (sum, cnt) in by_sub.values() {
            let sub_avg = *sum / (*cnt as f32);
            let weight = (*cnt as f32).max(1.0);
            weighted_sum += sub_avg * weight;
            total_weight += weight;
        }
        if total_weight <= 0.0 {
            0.0
        } else {
            ((weighted_sum / total_weight) * 100.0).clamp(0.0, 100.0)
        }
    }

    /// Builds a complete structured snapshot of a topic and all its subtopics for the live dashboard.
    pub fn topic_progress(&self, topic: &str) -> TopicProgress {
        let tk = normalize_key(topic);
        let mut display_topic = topic.to_string();
        let mut grouped: BTreeMap<String, (String, f32, usize, u32, u32)> = BTreeMap::new();

        for n in self.nodes.values() {
            if normalize_key(&n.topic) == tk {
                display_topic = n.topic.clone();
                let sk = normalize_key(&n.subtopic);
                let e = grouped
                    .entry(sk)
                    .or_insert_with(|| (n.subtopic.clone(), 0.0, 0, 0, 0));
                e.1 += n.mastery_score.clamp(0.0, 1.0);
                e.2 += 1;
                e.3 = e.3.saturating_add(n.success_count);
                e.4 = e.4.saturating_add(n.fail_count);
            }
        }

        let mut subtopics = Vec::with_capacity(grouped.len());
        for (sk, (label, sum, cnt, succ, fail)) in grouped {
            let pct = if cnt == 0 {
                0.0
            } else {
                ((sum / cnt as f32) * 100.0).clamp(0.0, 100.0)
            };
            let trend = self
                .subtopic_trends
                .get(&(tk.clone(), sk))
                .copied()
                .unwrap_or(MasteryTrend::Stable);
            subtopics.push(SubtopicProgress {
                subtopic: label,
                mastery_pct: pct,
                concept_count: cnt,
                successes: succ,
                failures: fail,
                trend,
            });
        }

        let overall_pct = self.topic_mastery_pct(topic);
        let trend = self
            .topic_trends
            .get(&tk)
            .copied()
            .unwrap_or(MasteryTrend::Stable);

        TopicProgress {
            topic: display_topic,
            overall_pct,
            trend,
            subtopics,
        }
    }

    /// Lists all distinct topics present in the causal graph.
    pub fn topics(&self) -> Vec<String> {
        let mut seen = BTreeMap::new();
        for n in self.nodes.values() {
            seen.entry(normalize_key(&n.topic))
                .or_insert_with(|| n.topic.clone());
        }
        seen.into_values().collect()
    }

    /// Selects the concept inside `topic` that most urgently needs practice or re-study
    /// (prioritizing high `fail_count` and lowest `mastery_score`).
    pub fn select_next_concept_for_practice(&self, topic: &str) -> Option<&ConceptNode> {
        let tk = normalize_key(topic);
        self.nodes
            .values()
            .filter(|n| normalize_key(&n.topic) == tk)
            .min_by(|a, b| {
                let score_a = a.mastery_score - (a.fail_count as f32 * 0.08);
                let score_b = b.mastery_score - (b.fail_count as f32 * 0.08);
                score_a
                    .partial_cmp(&score_b)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.id.cmp(&b.id))
            })
    }

    /// Serializes nodes belonging to `only_node_id` (or all nodes if `None`) to deterministic JSONL.
    pub fn to_jsonl(&self, only_node_id: Option<&str>) -> String {
        let mut out = String::new();
        for node in self.nodes.values() {
            if let Some(filter) = only_node_id {
                if node.node_id != filter {
                    continue;
                }
            }
            if let Ok(line) = serde_json::to_string(node) {
                out.push_str(&line);
                out.push('\n');
            }
        }
        out
    }

    /// Writes JSONL atomically (`.tmp` + rename) so Ctrl+C or power loss never corrupts shards.
    pub fn save_jsonl_atomic(&self, path: &Path, only_node_id: Option<&str>) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("No se pudo crear directorio '{}': {e}", parent.display()))?;
        }
        let payload = self.to_jsonl(only_node_id);
        let tmp = path.with_extension("jsonl.tmp");
        fs::write(&tmp, payload.as_bytes())
            .map_err(|e| format!("Error escribiendo '{}': {e}", tmp.display()))?;
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp, path).map_err(|e| {
            format!(
                "Error renombrando '{}' -> '{}': {e}",
                tmp.display(),
                path.display()
            )
        })
    }

    /// Loads and deterministically merges a JSONL file from disk into the in-memory graph.
    pub fn load_and_merge_file(&mut self, path: &Path) -> Result<ShardMergeReport, String> {
        if !path.is_file() {
            return Ok(ShardMergeReport::default());
        }
        let content = fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer shard '{}': {e}", path.display()))?;
        Ok(self.merge_jsonl_str(&content))
    }

    /// Conflict-free deterministic merge of any remote/peer JSONL shard string into `self`.
    /// Order-independent across multiple PCs (`pc_1`, `pc_2`, `pc_3`, `pc_4`), zero duplicates.
    pub fn merge_jsonl_str(&mut self, content: &str) -> ShardMergeReport {
        let mut report = ShardMergeReport::default();
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Ok(mut incoming) = serde_json::from_str::<ConceptNode>(line) else {
                report.malformed_lines += 1;
                continue;
            };
            if incoming.id.trim().is_empty() {
                incoming.id = ConceptNode::stable_id(
                    &incoming.topic,
                    &incoming.subtopic,
                    &incoming.precondition,
                    &incoming.action_sequence,
                );
            }

            if let Some(existing) = self.nodes.get_mut(&incoming.id) {
                if existing == &incoming {
                    report.skipped_duplicates += 1;
                } else {
                    merge_concept_in_place(existing, &incoming);
                    report.updated += 1;
                }
            } else {
                self.nodes.insert(incoming.id.clone(), incoming);
                report.inserted += 1;
            }
        }
        report
    }
}

fn merge_concept_in_place(target: &mut ConceptNode, incoming: &ConceptNode) {
    // Union measured_evidence preserving deduplicated deterministic order
    let mut ev_set: BTreeSet<String> = target.measured_evidence.iter().cloned().collect();
    for ev in &incoming.measured_evidence {
        ev_set.insert(ev.clone());
    }
    let mut merged_ev: Vec<String> = ev_set.into_iter().collect();
    if merged_ev.len() > 32 {
        merged_ev.drain(0..(merged_ev.len() - 32));
    }
    target.measured_evidence = merged_ev;

    // Take max counters (CRDT grow-only counters per concept) so merging in any order is commutative & idempotent
    target.success_count = target.success_count.max(incoming.success_count);
    target.fail_count = target.fail_count.max(incoming.fail_count);

    // Prefer fresher timestamp metadata while keeping deterministic mastery score
    if incoming.updated_at > target.updated_at {
        target.updated_at = incoming.updated_at.clone();
        target.mastery_score = incoming.mastery_score.clamp(0.0, 1.0);
        if !incoming.expected_outcome.is_empty() {
            target.expected_outcome = incoming.expected_outcome.clone();
        }
        if !incoming.source_video.is_empty() {
            target.source_video = incoming.source_video.clone();
        }
    } else if incoming.updated_at == target.updated_at {
        target.mastery_score = target.mastery_score.max(incoming.mastery_score).clamp(0.0, 1.0);
    }
}

fn compute_empirical_mastery(successes: u32, failures: u32) -> f32 {
    // Laplace-smoothed Bayesian success estimate scaled by sample confidence
    let total = (successes + failures) as f32;
    let smoothed = (successes as f32 + 0.5) / (total + 2.0);
    let volume_factor = (total / (total + 2.0)).clamp(0.25, 1.0);
    (smoothed * (0.5 + 0.5 * volume_factor)).clamp(0.0, 1.0)
}

pub fn normalize_key(s: &str) -> String {
    s.trim()
        .to_lowercase()
        .replace(['á', 'à', 'ä'], "a")
        .replace(['é', 'è', 'ë'], "e")
        .replace(['í', 'ì', 'ï'], "i")
        .replace(['ó', 'ò', 'ö'], "o")
        .replace(['ú', 'ù', 'ü'], "u")
        .replace('ñ', "n")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("doto_causal_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn mastery_score_rises_on_success_drops_on_failure_and_updates_global_average() {
        let mut graph = CausalGraph::new();
        let cpu_id = graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "procesador",
            "diagnostico_cpu",
            vec!["medir frecuencias y cache L3".into()],
            "identificar cuello de botella IPC",
            "https://example.test/cpu",
            "pc_1",
        ));
        let gpu_id = graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "diagnostico_gpu",
            vec!["medir ancho de banda VRAM".into()],
            "estimar presupuesto VRAM < 2 GB",
            "https://example.test/gpu",
            "pc_1",
        ));

        // Initial global mastery = average(0.15, 0.15) * 100 = 15%
        assert!((graph.topic_mastery_pct("hardware de pc") - 15.0).abs() < 0.01);

        // GPU succeeds twice -> rises cleanly
        let u1 = graph
            .record_practice_outcome(&gpu_id, true, "VRAM medida correctamente", None)
            .unwrap();
        assert_eq!(u1.trend, MasteryTrend::Up);
        assert!(u1.after_score > u1.before_score);
        let u2 = graph
            .record_practice_outcome(&gpu_id, true, "perfil RTX 3050 verificado", None)
            .unwrap();
        assert!(u2.after_score > u1.after_score);

        let after_gpu_ok = graph.topic_mastery_pct("hardware de pc");
        assert!(after_gpu_ok > 25.0);

        // CPU fails practice -> mastery_score drops & flags needs_refocus
        let u_fail = graph
            .record_practice_outcome(
                &cpu_id,
                false,
                "confusion entre nucleos fisicos y SMT",
                Some("re-estudiar arquitectura SMT"),
            )
            .unwrap();
        assert_eq!(u_fail.trend, MasteryTrend::Down);
        assert!(u_fail.needs_refocus);
        assert!(u_fail.after_score < u_fail.before_score);

        // Global topic average MUST equal exact weighted average of subtopics
        let cpu_pct = graph.subtopic_mastery_pct("hardware de pc", "procesador");
        let gpu_pct = graph.subtopic_mastery_pct("hardware de pc", "gpu");
        let expected_global = (cpu_pct + gpu_pct) / 2.0;
        let actual_global = graph.topic_mastery_pct("hardware de pc");
        assert!(
            (actual_global - expected_global).abs() < 0.05,
            "expected {expected_global}, got {actual_global}"
        );
        assert!(actual_global < after_gpu_ok);

        // Atomic JSONL roundtrip in tempdir
        let dir = unique_temp_dir("roundtrip");
        let file = dir.join("pc_1.jsonl");
        graph.save_jsonl_atomic(&file, Some("pc_1")).unwrap();
        let mut reloaded = CausalGraph::new();
        let rep = reloaded.load_and_merge_file(&file).unwrap();
        assert_eq!(rep.inserted, 2);
        assert_eq!(reloaded.len(), 2);
        assert!((reloaded.topic_mastery_pct("hardware de pc") - actual_global).abs() < 0.05);

        let _ = fs::remove_dir_all(&dir);
    }
}

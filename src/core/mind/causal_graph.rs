//! **Deterministic Rust Causal Mind — 0% Black Box (`causal_graph.rs`)**
//!
//! Replaces opaque LLM text generation with an auditable, human-readable JSONL causal graph.
//! Every piece of knowledge is stored as an inspectable `ConceptNode` recording:
//! - What precondition was observed
//! - Which concrete action sequence was hypothesized / executed
//! - What outcome was expected vs. what real evidence was measured
//! - Exact `success_count`, `fail_count`, `mastery_score (0.0..=1.0)`, `source_video`, `node_id`, `updated_at`.

use crate::core::atomic_file::StagedFile;
use crate::core::logger;
use crate::core::senses::SensoryEvent;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_CAUSAL_GRAPH_PATH: &str = "knowledge/causal_graph.jsonl";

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
    /// Immutable original creator node ID (auto-populated from `node_id` on legacy JSONL load).
    #[serde(default)]
    pub origin_node: String,
    /// Additive sorted set of every node that created or co-verified this concept (never loses authorship).
    #[serde(default)]
    pub contributors: BTreeSet<String>,
    pub updated_at: String,
}

impl ConceptNode {
    /// Ensures `origin_node` and `contributors` are always populated (backward compatible with legacy JSONL).
    pub fn normalize_authorship(&mut self) {
        let nid = self.node_id.trim().to_string();
        let orig = self.origin_node.trim().to_string();
        if orig.is_empty() && !nid.is_empty() {
            self.origin_node = nid.clone();
        }
        if !self.origin_node.trim().is_empty() {
            self.contributors.insert(self.origin_node.trim().to_string());
        }
        if !nid.is_empty() {
            self.contributors.insert(nid);
        }
    }

    /// Returns `true` if `node_id` created, owns, or co-verified this concept.
    pub fn belongs_to_node(&self, candidate_node_id: &str) -> bool {
        let cand = candidate_node_id.trim();
        if cand.is_empty() {
            return false;
        }
        self.node_id == cand || self.origin_node == cand || self.contributors.contains(cand)
    }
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
        let owner = node_id.into().trim().to_string();
        let mut contributors = BTreeSet::new();
        if !owner.is_empty() {
            contributors.insert(owner.clone());
        }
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
            // Honest v3.5.1+ baseline: 0% until real sensory or environment verification succeeds
            mastery_score: 0.0,
            source_video: source_video.into(),
            origin_node: owner.clone(),
            node_id: owner,
            contributors,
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
    /// Step 1 of boot hydration: local disk/shards have been loaded cleanly.
    local_loaded: bool,
    /// Step 2 of boot hydration: remote Drive sync completed cleanly (or Drive is unconfigured/local-only).
    /// Stays `false` if Drive returned HTTP 503/network error/corrupted shard so destructive writes stay blocked!
    remote_synced: bool,
    /// True if any local knowledge file or shard failed strict JSONL validation on load.
    /// Locks destructive saves & `.bak` rotation while immutable `.corrupt.<ts>` quarantine preserves data.
    local_corrupted: bool,
    /// Strict read-only mode (e.g. during `imagina` lab runs): physically forbids ANY disk write
    /// over production `knowledge/` or Drive shards even if `allow_explicit_clear = true`.
    read_only: bool,
    /// Immutable quarantine paths created during this session for corrupted local files.
    quarantined_files: Vec<PathBuf>,
    /// High-water mark of persisted node count seen on disk or remote shards (feeds No-Clobber Guard).
    last_known_persisted_count: usize,
}

impl CausalGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_local_loaded(&self) -> bool {
        self.local_loaded
    }

    pub fn is_remote_synced(&self) -> bool {
        self.remote_synced
    }

    pub fn is_local_corrupted(&self) -> bool {
        self.local_corrupted
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn set_read_only(&mut self, read_only: bool) {
        self.read_only = read_only;
        if read_only {
            self.remote_synced = false;
        }
    }

    pub fn quarantined_files(&self) -> &[PathBuf] {
        &self.quarantined_files
    }

    /// Strictly read-only loader for `imagina` / lab isolation:
    /// - Reads `primary_path` (and optionally `shards_dir/*.jsonl`) ONLY if they already exist.
    /// - NEVER creates directories, NEVER writes `.tmp`/`.bak`/`.corrupt`, NEVER touches Google Drive.
    /// - Returns a graph with `read_only = true` and `is_hydrated() == false` so all writes fail hard.
    pub fn load_read_only(primary_path: &Path, shards_dir: Option<&Path>) -> Self {
        let mut graph = Self::new();
        graph.ensure_local_read_only_loaded(primary_path, shards_dir);
        graph.read_only = true;
        graph
    }

    /// Additively loads any existing local disk nodes from `primary_path` and `shards_dir/*.jsonl`
    /// WITHOUT creating directories, WITHOUT modifying disk, and WITHOUT enabling destructive writes.
    /// Separates local read availability (`local_loaded = true`) from write/sync permission (`is_write_enabled()`).
    pub fn ensure_local_read_only_loaded(
        &mut self,
        primary_path: &Path,
        shards_dir: Option<&Path>,
    ) {
        if primary_path.is_file() {
            if let Ok(content) = fs::read_to_string(primary_path) {
                let _ = self.merge_jsonl_str(&content);
            }
        }
        if let Some(dir) = shards_dir {
            if dir.is_dir() {
                if let Ok(entries) = fs::read_dir(dir) {
                    let mut files: Vec<PathBuf> = entries
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| {
                            p.is_file()
                                && p.extension()
                                    .and_then(|s| s.to_str())
                                    .map(|e| e.eq_ignore_ascii_case("jsonl"))
                                    .unwrap_or(false)
                        })
                        .collect();
                    files.sort();
                    for f in files {
                        if let Ok(content) = fs::read_to_string(&f) {
                            let _ = self.merge_jsonl_str(&content);
                        }
                    }
                }
            }
        }
        self.local_loaded = true;
        self.last_known_persisted_count = self.last_known_persisted_count.max(self.nodes.len());
    }

    /// True ONLY when local loading succeeded without corruption, remote sync succeeded (or local-only),
    /// AND the graph is NOT in read-only mode.
    pub fn is_hydrated(&self) -> bool {
        self.local_loaded && self.remote_synced && !self.local_corrupted && !self.read_only
    }

    /// Explicit alias separating write/sync permission (`write_enabled`) from read-only local load (`is_local_loaded`).
    pub fn is_write_enabled(&self) -> bool {
        self.is_hydrated()
    }

    pub fn set_hydrated(&mut self, hydrated: bool) {
        if hydrated {
            if !self.local_corrupted {
                self.local_loaded = true;
                self.remote_synced = true;
                self.last_known_persisted_count =
                    self.last_known_persisted_count.max(self.nodes.len());
            }
        } else {
            self.remote_synced = false;
        }
    }

    pub fn set_remote_synced(&mut self, synced: bool) {
        self.remote_synced = synced;
        if synced {
            self.last_known_persisted_count = self.last_known_persisted_count.max(self.nodes.len());
        }
    }

    pub fn mark_local_corrupted(&mut self, quarantine_path: Option<PathBuf>) {
        self.local_corrupted = true;
        self.remote_synced = false;
        if let Some(qp) = quarantine_path {
            if !self.quarantined_files.contains(&qp) {
                self.quarantined_files.push(qp);
            }
        }
    }

    pub fn mark_local_loaded(&mut self) {
        self.local_loaded = true;
        self.last_known_persisted_count = self.last_known_persisted_count.max(self.nodes.len());
    }

    pub fn mark_remote_synced(&mut self) {
        if !self.local_corrupted {
            self.remote_synced = true;
            self.last_known_persisted_count =
                self.last_known_persisted_count.max(self.nodes.len());
        }
    }

    /// Marks both local and remote hydration complete (ignored if local corruption lock is active).
    pub fn mark_hydrated(&mut self) {
        self.local_loaded = true;
        if !self.local_corrupted {
            self.remote_synced = true;
        }
        self.last_known_persisted_count = self.last_known_persisted_count.max(self.nodes.len());
    }

    pub fn last_known_persisted_count(&self) -> usize {
        self.last_known_persisted_count
    }

    pub fn record_known_persisted_count(&mut self, count: usize) {
        self.last_known_persisted_count = self.last_known_persisted_count.max(count);
    }

    pub fn count_nodes_for_filter(&self, only_node_id: Option<&str>) -> usize {
        match only_node_id {
            Some(filter) => self
                .nodes
                .values()
                .filter(|n| n.belongs_to_node(filter))
                .count(),
            None => self.nodes.len(),
        }
    }

    /// Explicitly clears memory (only for intentional user wipe/reset commands).
    pub fn clear_explicit(&mut self) {
        self.nodes.clear();
        self.subtopic_trends.clear();
        self.topic_trends.clear();
        self.last_known_persisted_count = 0;
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Inserts or merges a hypothesis node without losing existing measured evidence or authorship.
    pub fn upsert_concept(&mut self, mut node: ConceptNode) -> String {
        node.normalize_authorship();
        let id = node.id.clone();
        if let Some(existing) = self.nodes.get_mut(&id) {
            merge_concept_in_place(existing, &node, None);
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
            // Controlled downward penalty on a real failed practice (never abruptly wipes to 0.0 on 1 fail)
            let penalty = (before * 0.30).clamp(0.05, 0.22);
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

    /// Serializes nodes belonging to `only_node_id` (created OR co-verified by that node,
    /// preserving full authorship) or all nodes if `None` to deterministic JSONL.
    pub fn to_jsonl(&self, only_node_id: Option<&str>) -> String {
        let mut out = String::new();
        for node in self.nodes.values() {
            if let Some(filter) = only_node_id {
                if !node.belongs_to_node(filter) {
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

    /// Writes JSONL atomically (`.tmp` + `.bak` backup + `rename`) with strict No-Clobber Guard.
    ///
    /// Refuses to overwrite a populated file on disk (or a graph whose last known persisted state
    /// had `> 0` nodes) with `0` nodes unless `save_jsonl_atomic_checked(..., true)` is explicitly called.
    pub fn save_jsonl_atomic(&self, path: &Path, only_node_id: Option<&str>) -> Result<(), String> {
        self.save_jsonl_atomic_checked(path, only_node_id, false)
    }

    /// Checked atomic persistence with explicit No-Clobber Guard + `.bak` backup before overwrite.
    pub fn save_jsonl_atomic_checked(
        &self,
        path: &Path,
        only_node_id: Option<&str>,
        allow_explicit_clear: bool,
    ) -> Result<(), String> {
        // Hard physical lock for read-only graphs (imagina/lab): NEVER writes to disk under any circumstance!
        if self.read_only {
            return Err(format!(
                "Read-Only Guard: prohibida cualquier escritura sobre '{}' desde un CausalGraph en modo solo-lectura.",
                path.display()
            ));
        }

        let on_disk_count = count_jsonl_records_on_disk(path);
        let writing_count = self.count_nodes_for_filter(only_node_id);

        if !allow_explicit_clear {
            // 0. Local Corruption Lock: NEVER overwrite a corrupted file or rotate/clobber its `.bak`!
            if self.local_corrupted || file_on_disk_is_corrupted(path) {
                return Err(format!(
                    "No-Clobber Guard (LocalCorrupted): bloqueada escritura sobre '{}' y preservado .bak/cuarentena (local_corrupted={}).",
                    path.display(),
                    self.local_corrupted
                ));
            }
            // 1. Refuse overwriting populated disk file before FULL hydration (local_loaded && remote_synced) completes
            if !self.is_hydrated() && on_disk_count > 0 {
                return Err(format!(
                    "No-Clobber Guard: grafo aun no hidratado completamente (local_loaded={}, remote_synced={}); bloqueada escritura sobre '{}' ({on_disk_count} nodos en disco).",
                    self.local_loaded,
                    self.remote_synced,
                    path.display()
                ));
            }
            // 2. Refuse writing 0 nodes over a populated disk file or previously known populated graph
            if (self.nodes.is_empty() || writing_count == 0)
                && (on_disk_count > 0 || (only_node_id.is_none() && self.last_known_persisted_count > 0))
            {
                return Err(format!(
                    "No-Clobber Guard: bloqueada escritura vacia (0 nodos) sobre '{}' (en disco: {}, ultimo estado conocido: {}).",
                    path.display(),
                    on_disk_count,
                    self.last_known_persisted_count
                ));
            }
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("No se pudo crear directorio '{}': {e}", parent.display()))?;
            }
        }

        let payload = self.to_jsonl(only_node_id);
        let tmp = append_suffix(path, ".tmp");
        let pending = StagedFile::write(&tmp, payload.as_bytes())
            .map_err(|e| format!("Error preparando temporal exclusivo '{}': {e}", tmp.display()))?;

        // Create automatic `.bak` backup before replacing an existing populated file
        if path.is_file() && on_disk_count > 0 {
            let bak = append_suffix(path, ".bak");
            let bak_tmp = append_suffix(path, ".bak.tmp");
            let previous = fs::read(path)
                .map_err(|e| format!("Error leyendo grafo previo '{}': {e}", path.display()))?;
            StagedFile::write(&bak_tmp, &previous)
                .and_then(|backup| backup.publish(&bak))
                .map_err(|e| format!("Error guardando respaldo '{}': {e}", bak.display()))?;
        }

        pending.publish(path).map_err(|e| {
            format!(
                "Error renombrando '{}' -> '{}': {e}",
                tmp.display(),
                path.display()
            )
        })
    }

    /// Loads and deterministically merges a JSONL file from disk into the in-memory graph.
    /// Strict v3.5.4 corruption handling: if ANY line in the local file is corrupted, copies it into
    /// an immutable timestamped quarantine (`<name>.corrupt.<unix_ts>`) WITHOUT touching `.bak`,
    /// locks destructive writes (`local_corrupted = true`, `hydrated = false`), and logs the error.
    pub fn load_and_merge_file(&mut self, path: &Path) -> Result<ShardMergeReport, String> {
        self.load_and_merge_file_for_node(path, None)
    }

    pub fn load_and_merge_file_for_node(
        &mut self,
        path: &Path,
        local_node_id: Option<&str>,
    ) -> Result<ShardMergeReport, String> {
        if !path.is_file() {
            return Ok(ShardMergeReport::default());
        }
        let content = fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer shard '{}': {e}", path.display()))?;

        if let Err(bad_lines) = validate_jsonl_strict(&content) {
            let quarantine_path = quarantine_corrupted_file(path).ok();
            self.mark_local_corrupted(quarantine_path.clone());
            let details: Vec<String> = bad_lines
                .iter()
                .map(|(ln, msg)| format!("linea {ln}: {msg}"))
                .collect();
            logger::log_error(
                "causal_graph",
                &format!(
                    "LocalCorrupted en '{}' ({}) | cuarentena={:?} | .bak preservado y guardado bloqueado",
                    path.display(),
                    details.join("; "),
                    quarantine_path.as_ref().map(|p| p.display().to_string())
                ),
            );
            // Salvage valid lines into memory for read-only inspection while keeping writes locked
            let mut rep = self.merge_jsonl_str_for_node(&content, local_node_id);
            rep.malformed_lines = rep.malformed_lines.max(bad_lines.len());
            self.record_known_persisted_count(self.nodes.len().max(1));
            return Ok(rep);
        }

        let rep = self.merge_jsonl_str_for_node(&content, local_node_id);
        let disk_count = count_jsonl_records_str(&content);
        self.record_known_persisted_count(disk_count);
        self.record_known_persisted_count(self.nodes.len());
        Ok(rep)
    }

    /// Conflict-free deterministic merge of any remote/peer JSONL shard string into `self`.
    /// Order-independent across multiple PCs (`pc_1`, `pc_2`, `pc_3`, `pc_4`), zero duplicates,
    /// and strictly additive authorship (`origin_node` + `contributors` preserved).
    pub fn merge_jsonl_str(&mut self, content: &str) -> ShardMergeReport {
        self.merge_jsonl_str_for_node(content, None)
    }

    /// Deterministic merge that also preserves `local_node_id` as active `node_id` whenever the
    /// local PC authored or co-verified a shared concept (while keeping `origin_node` & `contributors`).
    pub fn merge_jsonl_str_for_node(
        &mut self,
        content: &str,
        local_node_id: Option<&str>,
    ) -> ShardMergeReport {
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
            incoming.normalize_authorship();

            if let Some(existing) = self.nodes.get_mut(&incoming.id) {
                existing.normalize_authorship();
                if existing == &incoming {
                    report.skipped_duplicates += 1;
                } else {
                    merge_concept_in_place(existing, &incoming, local_node_id);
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

fn merge_concept_in_place(
    target: &mut ConceptNode,
    incoming: &ConceptNode,
    local_node_id: Option<&str>,
) {
    target.normalize_authorship();

    // Immutable origin + strictly additive contributors (NEVER drop authorship across PCs!)
    if target.origin_node.trim().is_empty() && !incoming.origin_node.trim().is_empty() {
        target.origin_node = incoming.origin_node.trim().to_string();
    }
    if !incoming.origin_node.trim().is_empty() {
        target
            .contributors
            .insert(incoming.origin_node.trim().to_string());
    }
    if !incoming.node_id.trim().is_empty() {
        target
            .contributors
            .insert(incoming.node_id.trim().to_string());
    }
    for c in &incoming.contributors {
        if !c.trim().is_empty() {
            target.contributors.insert(c.trim().to_string());
        }
    }
    // Never overwrite local node ownership when merging a remote shard into the local PC
    if let Some(local_nid) = local_node_id {
        if target.belongs_to_node(local_nid) {
            target.node_id = local_nid.to_string();
        }
    }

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
    let incoming_practiced = incoming.success_count > 0 || incoming.fail_count > 0;
    let target_practiced = target.success_count > 0 || target.fail_count > 0;
    target.success_count = target.success_count.max(incoming.success_count);
    target.fail_count = target.fail_count.max(incoming.fail_count);

    // STRICT v3.5.3 RULE: Repeating an unpracticed observation (success_count=0, fail_count=0,
    // mastery_score=0.0) MUST NEVER reset or reduce a previously verified `mastery_score`!
    if incoming_practiced {
        if !target_practiced || incoming.updated_at > target.updated_at {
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
    } else if !target_practiced && incoming.updated_at > target.updated_at {
        // Both unpracticed: update descriptive metadata without ever lowering mastery_score
        target.updated_at = incoming.updated_at.clone();
        target.mastery_score = target.mastery_score.max(incoming.mastery_score).clamp(0.0, 1.0);
        if !incoming.expected_outcome.is_empty() {
            target.expected_outcome = incoming.expected_outcome.clone();
        }
        if !incoming.source_video.is_empty() {
            target.source_video = incoming.source_video.clone();
        }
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

/// Strictly validates every non-empty line in a JSONL shard before merging or overwriting.
/// Returns `Ok(valid_count)` only if ALL non-empty lines deserialize cleanly into valid `ConceptNode`s;
/// otherwise returns `Err` listing `(1_based_line_number, reason)` for every corrupted line.
pub fn validate_jsonl_strict(content: &str) -> Result<usize, Vec<(usize, String)>> {
    let mut valid = 0usize;
    let mut errors = Vec::new();
    for (idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line_no = idx + 1;
        match serde_json::from_str::<ConceptNode>(line) {
            Ok(node) => {
                if node.topic.trim().is_empty() || node.subtopic.trim().is_empty() {
                    errors.push((
                        line_no,
                        "ConceptNode invalido: topic o subtopic vacio".to_string(),
                    ));
                } else {
                    valid += 1;
                }
            }
            Err(e) => {
                errors.push((line_no, format!("JSON corrupto: {e}")));
            }
        }
    }
    if errors.is_empty() {
        Ok(valid)
    } else {
        Err(errors)
    }
}

pub fn count_jsonl_records_str(content: &str) -> usize {
    content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter(|l| serde_json::from_str::<ConceptNode>(l).is_ok())
        .count()
}

pub fn count_jsonl_records_on_disk(path: &Path) -> usize {
    let Ok(content) = fs::read_to_string(path) else {
        return 0;
    };
    count_jsonl_records_str(&content)
}

/// Returns `true` if `path` exists on disk and fails strict JSONL validation (corrupted local file).
pub fn file_on_disk_is_corrupted(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    match fs::read_to_string(path) {
        Ok(content) => validate_jsonl_strict(&content).is_err(),
        Err(_) => true,
    }
}

/// Copies a corrupted local file into an immutable timestamped quarantine (`<name>.corrupt.<unix_ts>`)
/// WITHOUT touching or overwriting any existing `.bak` or earlier `.corrupt.*` quarantine files.
/// Idempotent across repeated restarts: if an identical-bytes quarantine already exists for this
/// file, returns that immutable quarantine path without overwriting anything.
pub fn quarantine_corrupted_file(path: &Path) -> Result<PathBuf, String> {
    let raw = fs::read(path)
        .map_err(|e| format!("No se pudo leer archivo corrupto '{}': {e}", path.display()))?;
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let base_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("causal_graph.jsonl");
    let prefix = format!("{base_name}.corrupt.");

    // If an identical immutable quarantine already exists from a prior restart, reuse it safely
    if let Ok(entries) = fs::read_dir(parent) {
        let mut existing: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.starts_with(&prefix))
                        .unwrap_or(false)
            })
            .collect();
        existing.sort();
        for cand in existing {
            if let Ok(prev_bytes) = fs::read(&cand) {
                if prev_bytes == raw {
                    return Ok(cand);
                }
            }
        }
    }

    let unix_ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut candidate = append_suffix(path, &format!(".corrupt.{unix_ts}"));
    let mut seq = 1u32;
    while candidate.exists() {
        candidate = append_suffix(path, &format!(".corrupt.{unix_ts}.{seq}"));
        seq = seq.saturating_add(1);
    }

    fs::write(&candidate, &raw).map_err(|e| {
        format!(
            "No se pudo escribir cuarentena '{}': {e}",
            candidate.display()
        )
    })?;
    Ok(candidate)
}

fn append_suffix(path: &Path, suffix: &str) -> std::path::PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(suffix);
    std::path::PathBuf::from(os)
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

        // Honest v3.5.1 initial global mastery = 0% until verified
        assert_eq!(graph.topic_mastery_pct("hardware de pc"), 0.0);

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

        // CPU passes once then fails -> rises then drops & flags needs_refocus
        let _ = graph
            .record_practice_outcome(&cpu_id, true, "nucleos fisicos medidos", None)
            .unwrap();
        let before_cpu_fail = graph.topic_mastery_pct("hardware de pc");
        assert!(before_cpu_fail > 25.0);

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
        assert!(actual_global < before_cpu_fail);

        // Atomic JSONL roundtrip in tempdir
        graph.mark_hydrated();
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

    #[test]
    fn no_clobber_guard_rejects_empty_save_over_populated_file_and_creates_bak_backup() {
        let dir = unique_temp_dir("no_clobber");
        let primary = dir.join("causal_graph.jsonl");

        let mut graph = CausalGraph::new();
        graph.mark_hydrated();
        let id = graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_limit",
            vec!["medir VRAM".into()],
            "tope < 2GB",
            "https://example.test/gpu",
            "pc_1",
        ));
        graph
            .record_practice_outcome(&id, true, "RTX 3050 verificada", None)
            .unwrap();
        graph.save_jsonl_atomic(&primary, None).unwrap();
        assert_eq!(count_jsonl_records_on_disk(&primary), 1);

        // Second save with an additional node MUST create a `.bak` backup of the prior version
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "procesador",
            "cores",
            vec!["contar nucleos".into()],
            "hilos disponibles",
            "https://example.test/cpu",
            "pc_1",
        ));
        graph.save_jsonl_atomic(&primary, None).unwrap();
        let bak_path = append_suffix(&primary, ".bak");
        assert!(bak_path.is_file(), "Debe existir respaldo automatico .bak");
        assert_eq!(count_jsonl_records_on_disk(&bak_path), 1);
        assert_eq!(count_jsonl_records_on_disk(&primary), 2);

        // 1. Unhydrated empty graph MUST be blocked from overwriting populated file
        let empty_unhydrated = CausalGraph::new();
        let err1 = empty_unhydrated.save_jsonl_atomic(&primary, None).unwrap_err();
        assert!(err1.contains("No-Clobber Guard"), "err was: {err1}");
        assert_eq!(count_jsonl_records_on_disk(&primary), 2);

        // 2. Hydrated empty graph MUST STILL be blocked from overwriting populated file
        let mut empty_hydrated = CausalGraph::new();
        empty_hydrated.mark_hydrated();
        let err2 = empty_hydrated.save_jsonl_atomic(&primary, None).unwrap_err();
        assert!(err2.contains("No-Clobber Guard"), "err was: {err2}");
        assert_eq!(count_jsonl_records_on_disk(&primary), 2);

        // 3. Previously hydrated populated graph that lost its in-memory nodes MUST also be blocked
        let mut wiped_in_mem = CausalGraph::new();
        wiped_in_mem.load_and_merge_file(&primary).unwrap();
        wiped_in_mem.mark_hydrated();
        wiped_in_mem.nodes.clear();
        let err3 = wiped_in_mem.save_jsonl_atomic(&primary, None).unwrap_err();
        assert!(err3.contains("No-Clobber Guard"), "err was: {err3}");
        assert_eq!(count_jsonl_records_on_disk(&primary), 2);

        // 4. Explicit clear command (allow_explicit_clear = true) is allowed
        wiped_in_mem.clear_explicit();
        wiped_in_mem
            .save_jsonl_atomic_checked(&primary, None, true)
            .unwrap();
        assert_eq!(count_jsonl_records_on_disk(&primary), 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bidirectional_merge_between_two_nodes_preserves_own_records_and_authorship() {
        // PC A has 2 own records (1 shared concept + 1 exclusive A)
        let mut graph_a = CausalGraph::new();
        graph_a.mark_hydrated();
        let shared_a = graph_a.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_budget",
            vec!["medir vram < 2GB".into()],
            "evitar OOM",
            "vid_shared",
            "pc_a",
        ));
        graph_a
            .record_practice_outcome(&shared_a, true, "evidencia_pc_a", None)
            .unwrap();
        graph_a.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "cabello",
            "curvas_bezier",
            vec!["crear curva con taper".into()],
            "mechon con volumen",
            "vid_a",
            "pc_a",
        ));
        let shard_a_before = graph_a.to_jsonl(Some("pc_a"));
        assert_eq!(count_jsonl_records_str(&shard_a_before), 2);

        // PC B has 2 own records (same shared concept + 1 exclusive B)
        let mut graph_b = CausalGraph::new();
        graph_b.mark_hydrated();
        let shared_b = graph_b.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_budget",
            vec!["medir vram < 2GB".into()],
            "evitar OOM",
            "vid_shared",
            "pc_b",
        ));
        assert_eq!(shared_a, shared_b);
        graph_b
            .record_practice_outcome(&shared_b, true, "evidencia_pc_b", None)
            .unwrap();
        graph_b.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "ownership",
            "borrow_checker",
            vec!["pasar referencia".into()],
            "compila sin clonar",
            "vid_b",
            "pc_b",
        ));
        let shard_b_before = graph_b.to_jsonl(Some("pc_b"));
        assert_eq!(count_jsonl_records_str(&shard_b_before), 2);

        // Bidirectional merge: PC A pulls PC B, AND PC B pulls PC A (even when PC A loads first!)
        graph_a.merge_jsonl_str_for_node(&shard_b_before, Some("pc_a"));

        let mut graph_b_reboot = CausalGraph::new();
        graph_b_reboot.mark_hydrated();
        // Deliberately load pc_a BEFORE pc_b to reproduce the exact alphabetical overwrite bug!
        graph_b_reboot.merge_jsonl_str_for_node(&shard_a_before, Some("pc_b"));
        graph_b_reboot.merge_jsonl_str_for_node(&shard_b_before, Some("pc_b"));

        // Global knowledge merged cleanly to 3 deduplicated concepts on BOTH PCs
        assert_eq!(graph_a.len(), 3);
        assert_eq!(graph_b_reboot.len(), 3);

        // CRITICAL: NEITHER PC loses own shard records (both retain all 2 own records!)
        let shard_a_after = graph_a.to_jsonl(Some("pc_a"));
        let shard_b_after = graph_b_reboot.to_jsonl(Some("pc_b"));
        assert_eq!(
            count_jsonl_records_str(&shard_a_after),
            2,
            "pc_a no debe perder registros propios tras el merge"
        );
        assert_eq!(
            count_jsonl_records_str(&shard_b_after),
            2,
            "pc_b no debe caer de 2 registros propios a 1 tras el merge"
        );

        // Both PCs preserve additive authorship (`contributors` contains BOTH pc_a and pc_b)
        let node_on_a = graph_a.nodes.get(&shared_a).unwrap();
        let node_on_b = graph_b_reboot.nodes.get(&shared_b).unwrap();
        assert!(node_on_a.contributors.contains("pc_a"));
        assert!(node_on_a.contributors.contains("pc_b"));
        assert_eq!(node_on_a.node_id, "pc_a");
        assert!(!node_on_a.origin_node.is_empty());

        assert!(node_on_b.contributors.contains("pc_a"));
        assert!(node_on_b.contributors.contains("pc_b"));
        assert_eq!(node_on_b.node_id, "pc_b");
        assert!(!node_on_b.origin_node.is_empty());
    }

    #[test]
    fn repeating_observation_without_practice_preserves_28_33_mastery_exactly() {
        let mut graph = CausalGraph::new();
        graph.mark_hydrated();

        let id = graph.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "context=hardware de pc::gpu@t=0ms",
            vec!["medir presupuesto VRAM".into()],
            "evitar OOM en RTX 3050",
            "real://hardware/gpu",
            "pc_a",
        ));

        // Simulate verified mastery at exactly 28.33% (0.2833) with 1 recorded success
        {
            let node = graph.nodes.get_mut(&id).unwrap();
            node.success_count = 1;
            node.mastery_score = 0.2833;
            node.updated_at = "2026-12-27T10:00:00Z".to_string();
        }
        assert!((graph.subtopic_mastery_pct("hardware de pc", "gpu") - 28.33).abs() < 0.01);

        // Repeat observation WITHOUT practice (newer timestamp, success_count=0, mastery_score=0.0!)
        let mut repeated_obs = ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "context=hardware de pc::gpu@t=0ms",
            vec!["medir presupuesto VRAM".into()],
            "evitar OOM en RTX 3050",
            "real://hardware/gpu",
            "pc_a",
        );
        repeated_obs.updated_at = "2026-12-27T12:00:00Z".to_string(); // Strictly newer!
        assert_eq!(repeated_obs.id, id);
        assert_eq!(repeated_obs.mastery_score, 0.0);

        graph.upsert_concept(repeated_obs);

        // MUST preserve exact 28.33% mastery — NEVER drop to 0%!
        let preserved = graph.subtopic_mastery_pct("hardware de pc", "gpu");
        assert!(
            (preserved - 28.33).abs() < 0.01,
            "Observacion repetida sin practica bajo el dominio de 28.33% a {preserved:.2}%"
        );
        assert_eq!(graph.nodes.get(&id).unwrap().success_count, 1);
    }

    #[test]
    fn corrupted_local_jsonl_preserves_quarantine_and_bak_across_three_consecutive_restarts() {
        let dir = unique_temp_dir("corrupt_3_restarts");
        let primary = dir.join("causal_graph.jsonl");
        let bak_path = append_suffix(&primary, ".bak");

        // 1. Seed a healthy prior primary file + healthy `.bak` backup
        let mut healthy = CausalGraph::new();
        healthy.mark_hydrated();
        let id = healthy.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "gpu",
            "vram_limit",
            vec!["medir VRAM".into()],
            "tope 1800MB",
            "vid_gpu",
            "pc_a",
        ));
        healthy
            .record_practice_outcome(&id, true, "medicion real OK", None)
            .unwrap();
        healthy.save_jsonl_atomic(&primary, None).unwrap();
        // Trigger a second valid save so a healthy `.bak` exists
        healthy.upsert_concept(ConceptNode::new_hypothesis(
            "hardware de pc",
            "procesador",
            "cores",
            vec!["contar hilos".into()],
            "hilos medidos",
            "vid_cpu",
            "pc_a",
        ));
        healthy.save_jsonl_atomic(&primary, None).unwrap();
        assert!(bak_path.is_file());
        let original_bak_bytes = fs::read(&bak_path).unwrap();
        assert!(!original_bak_bytes.is_empty());

        // 2. Corrupt the local primary file on disk
        let healthy_primary_str = fs::read_to_string(&primary).unwrap();
        let corrupted_str = format!("{healthy_primary_str}{{\"id\":\"corrupt\", \"topic\": UNTERMINATED\n");
        fs::write(&primary, corrupted_str.as_bytes()).unwrap();

        // 3. Simulate 3 consecutive restarts (load -> detect corruption -> attempted save blocked!)
        let mut quarantine_seen: Option<PathBuf> = None;
        for restart in 1..=3 {
            let mut rebooted = CausalGraph::new();
            let rep = rebooted.load_and_merge_file(&primary).unwrap();
            assert!(rep.malformed_lines >= 1, "Reinicio {restart} debe detectar corrupcion");
            assert!(
                rebooted.is_local_corrupted(),
                "Reinicio {restart} debe mantener local_corrupted=true"
            );
            assert!(
                !rebooted.is_hydrated(),
                "Reinicio {restart} debe mantener hydrated=false"
            );
            assert!(
                !rebooted.quarantined_files().is_empty(),
                "Reinicio {restart} debe registrar archivo en cuarentena"
            );
            let qpath = rebooted.quarantined_files()[0].clone();
            assert!(qpath.is_file(), "Cuarentena debe existir en reinicio {restart}");
            assert_eq!(
                fs::read_to_string(&qpath).unwrap(),
                corrupted_str,
                "Cuarentena inmutable debe conservar el contenido dañado exacto"
            );
            if let Some(ref first_q) = quarantine_seen {
                assert_eq!(&qpath, first_q);
            } else {
                quarantine_seen = Some(qpath);
            }

            // Destructive save attempt on every restart MUST be rejected!
            let save_err = rebooted.save_jsonl_atomic(&primary, None).unwrap_err();
            assert!(save_err.contains("LocalCorrupted"), "err was: {save_err}");

            // Healthy `.bak` MUST survive 100% untouched byte-for-byte after restart 1, 2, AND 3!
            assert_eq!(
                fs::read(&bak_path).unwrap(),
                original_bak_bytes,
                "El respaldo .bak sano fue alterado en el reinicio {restart}"
            );
            // Primary corrupted file MUST NOT be wiped or overwritten either
            assert_eq!(fs::read_to_string(&primary).unwrap(), corrupted_str);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}

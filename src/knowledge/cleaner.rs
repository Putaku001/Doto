use crate::brain::json_tolerant::clean_corrupted_text_item;
use crate::hands::shortcuts::is_blacklisted_hotkey;
use crate::knowledge::{KnowledgeStore, MAX_DISCOVERED_SUBTOPICS_PER_TOPIC};
use crate::learning::sources::{is_source_relevant, is_subtopic_relevant};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default)]
pub struct CleanupReport {
    pub backup_path: Option<PathBuf>,
    pub removed_cards: usize,
    pub removed_sources: usize,
    pub removed_subtopics: usize,
    pub cleaned_strings: usize,
    pub kept_cards: usize,
}

/// Safely backs up `knowledge/doto_knowledge.json` to `knowledge/doto_knowledge.v1_backup.json`
/// (without overwriting an existing backup), purges cards/sources from junk/off-domain origins,
/// strips corrupted JSON fragments & blacklisted hotkeys, enforces the max-4 discovered subtopic cap,
/// and recalculates clean mastery percentages while preserving all good verified cards.
pub fn cleanup_knowledge_v1_to_v2(
    store: &mut KnowledgeStore,
    backup_path: &Path,
) -> Result<CleanupReport, String> {
    let mut report = CleanupReport::default();

    // 1. Create one-time backup of v1 file before modifying
    let src_path = store.knowledge_path().to_path_buf();
    if src_path.is_file() && !backup_path.is_file() {
        if let Some(parent) = backup_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::copy(&src_path, backup_path).map_err(|e| {
            format!(
                "No se pudo respaldar '{}' en '{}': {e}",
                src_path.display(),
                backup_path.display()
            )
        })?;
        report.backup_path = Some(backup_path.to_path_buf());
    } else if backup_path.is_file() {
        report.backup_path = Some(backup_path.to_path_buf());
    }

    let mut total_sources_clean: u64 = 0;
    let mut total_images_clean: u64 = 0;
    let mut total_practices_clean: u64 = 0;

    for topic in store.doc.topics.values_mut() {
        let topic_id = topic.id.clone();

        // Build map of source_id -> title so cards can be validated against source title
        let source_titles: std::collections::HashMap<String, String> = topic
            .sources_consulted
            .iter()
            .map(|s| (s.source_id.clone(), s.title.clone()))
            .collect();

        // Identify junk source IDs
        let mut bad_source_ids: HashSet<String> = HashSet::new();
        for s in &topic.sources_consulted {
            if is_source_relevant(&topic_id, &s.title, None).is_err() {
                bad_source_ids.insert(s.source_id.clone());
            }
        }

        // 2. Purge junk consulted sources
        let before_sources = topic.sources_consulted.len();
        topic
            .sources_consulted
            .retain(|s| !bad_source_ids.contains(&s.source_id));
        report.removed_sources += before_sources.saturating_sub(topic.sources_consulted.len());

        // 3. Purge junk cards & sanitize remaining good cards
        let before_cards = topic.cards.len();
        let mut kept_cards = Vec::with_capacity(topic.cards.len());
        let mut kept_card_ids = HashSet::new();

        for mut card in std::mem::take(&mut topic.cards) {
            if bad_source_ids.contains(&card.source_id) {
                continue;
            }
            if let Some(title) = source_titles.get(&card.source_id) {
                if is_source_relevant(&topic_id, title, None).is_err() {
                    continue;
                }
            }
            // Also check card text for explicit non-Blender app leaks
            if is_source_relevant(
                &topic_id,
                &format!("Blender {}", card.subtopic),
                Some(&card.conceptual_reasoning),
            )
            .is_err()
            {
                continue;
            }

            // Sanitize corrupted string fragments & blacklisted hotkeys inside the kept card
            if let Some(clean_reason) = clean_corrupted_text_item(&card.conceptual_reasoning) {
                if clean_reason != card.conceptual_reasoning {
                    report.cleaned_strings += 1;
                }
                card.conceptual_reasoning = clean_reason;
            }

            for step in &mut card.gui_workflow {
                if let Some(clean_desc) = clean_corrupted_text_item(&step.action_description) {
                    if clean_desc != step.action_description {
                        report.cleaned_strings += 1;
                    }
                    step.action_description = clean_desc;
                }
                let orig_sc = step.shortcuts.len();
                step.shortcuts = step
                    .shortcuts
                    .iter()
                    .filter_map(|s| clean_corrupted_text_item(s))
                    .filter(|s| !is_blacklisted_hotkey(s))
                    .collect();
                if step.shortcuts.len() != orig_sc {
                    report.cleaned_strings += 1;
                }

                let orig_ui = step.ui_controls.len();
                step.ui_controls = step
                    .ui_controls
                    .iter()
                    .filter_map(|s| clean_corrupted_text_item(s))
                    .collect();
                if step.ui_controls.len() != orig_ui {
                    report.cleaned_strings += 1;
                }
            }

            let orig_vc = card.visual_checks.len();
            card.visual_checks = card
                .visual_checks
                .iter()
                .filter_map(|s| clean_corrupted_text_item(s))
                .collect();
            if card.visual_checks.len() != orig_vc {
                report.cleaned_strings += 1;
            }

            let orig_ds = card.discovered_subtopics.len();
            card.discovered_subtopics = card
                .discovered_subtopics
                .iter()
                .filter_map(|s| clean_corrupted_text_item(s))
                .filter(|s| is_subtopic_relevant(&topic_id, s))
                .take(2)
                .collect();
            if card.discovered_subtopics.len() != orig_ds {
                report.cleaned_strings += 1;
            }

            kept_card_ids.insert(card.id.clone());
            kept_cards.push(card);
        }

        report.removed_cards += before_cards.saturating_sub(kept_cards.len());
        report.kept_cards += kept_cards.len();
        topic.cards = kept_cards;

        // 4. Filter practice results whose card was purged (keeping standalone practices) & sanitize defects
        topic.practice_results.retain(|p| {
            p.card_id.starts_with("practice_") || kept_card_ids.contains(&p.card_id)
        });
        for pr in &mut topic.practice_results {
            let orig_def = pr.defects.len();
            pr.defects = pr
                .defects
                .iter()
                .filter_map(|d| clean_corrupted_text_item(d))
                .collect();
            if pr.defects.len() != orig_def {
                report.cleaned_strings += 1;
            }
        }

        // 5. Enforce max-4 discovered subtopics and remove off-domain / corrupted subtopics
        let before_disc = topic.discovered_subtopics.len();
        let mut clean_disc: Vec<String> = Vec::new();
        for s in &topic.discovered_subtopics {
            if let Some(cs) = clean_corrupted_text_item(s) {
                if is_subtopic_relevant(&topic_id, &cs)
                    && !clean_disc
                        .iter()
                        .any(|e| e.eq_ignore_ascii_case(&cs))
                {
                    clean_disc.push(cs);
                    if clean_disc.len() >= MAX_DISCOVERED_SUBTOPICS_PER_TOPIC {
                        break;
                    }
                }
            }
        }
        report.removed_subtopics += before_disc.saturating_sub(clean_disc.len());
        topic.discovered_subtopics = clean_disc;

        // Trim pending_subtopics to base + clean discovered (max 8 clean entries)
        let mut clean_pending: Vec<String> = Vec::new();
        for s in &topic.pending_subtopics {
            if let Some(cs) = clean_corrupted_text_item(s) {
                if is_subtopic_relevant(&topic_id, &cs)
                    && !clean_pending.iter().any(|e| e.eq_ignore_ascii_case(&cs))
                {
                    clean_pending.push(cs);
                    if clean_pending.len() >= 8 {
                        break;
                    }
                }
            }
        }
        topic.pending_subtopics = clean_pending;

        // 6. Recompute honest clean mastery units from kept cards, images, and real practices (>=3% pixel diff)
        topic.verified_concept_units = (topic.cards.len() as f64) * 0.45;
        let imgs_sum: usize = topic.sources_consulted.iter().map(|s| s.images_analyzed).sum();
        topic.verified_image_units = (imgs_sum as f64) * 0.14;
        let real_pass_sum: f64 = topic
            .practice_results
            .iter()
            .filter(|p| p.approved && p.pixel_change_ratio >= 0.03)
            .map(|p| 0.55 * (p.score as f64).clamp(0.1, 1.0))
            .sum();
        topic.verified_practice_units = real_pass_sum;
        topic.visual_penalty_units = 0.0;
        topic.mastery_pct = topic.compute_mastery_pct();

        total_sources_clean += topic.sources_consulted.len() as u64;
        total_images_clean += imgs_sum as u64;
        total_practices_clean += topic.practice_results.len() as u64;
    }

    store.doc.total_sources_studied = total_sources_clean;
    store.doc.total_images_seen = total_images_clean;
    store.doc.total_gui_practices = total_practices_clean;
    store.refresh_overall_mastery();
    store.save_atomic()?;

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::planner::PlannedTopic;
    use crate::knowledge::{ConsultedSource, GuiWorkflowStep, KnowledgeCard};
    use chrono::Utc;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn cleanup_creates_backup_purges_junk_and_preserves_verified_cards() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_clean_v2_{nanos}"));
        let k_path = dir.join("doto_knowledge.json");
        let s_path = dir.join("seen_sources.json");
        let backup_path = dir.join("doto_knowledge.v1_backup.json");

        let mut store = KnowledgeStore::load_or_create(k_path.clone(), s_path).unwrap();
        store.ensure_topic(&PlannedTopic {
            id: "cabello_curvas".into(),
            name: "Cabello Curvas".into(),
            description: "Curvas Bezier".into(),
            subtopics: vec!["bezier".into(), "bevel".into(), "tilt".into()],
            search_queries: vec![],
            video_queries: vec![],
            seed_urls: vec![],
            practice_goal: "Bezier".into(),
        });

        let topic = store.doc.topics.get_mut("cabello_curvas").unwrap();
        topic.sources_consulted = vec![
            ConsultedSource {
                source_id: "web:good".into(),
                url_or_path: "https://docs.blender.org/manual/en/latest/modeling/curves/structure.html".into(),
                title: "Curve Structure - Blender 5.3 Manual".into(),
                kind: "article".into(),
                studied_at: Utc::now().to_rfc3339(),
                images_analyzed: 1,
            },
            ConsultedSource {
                source_id: "yt:bad1".into(),
                url_or_path: "https://www.youtube.com/watch?v=bad1".into(),
                title: "If You Don't Learn D5 Render With This Video".into(),
                kind: "video".into(),
                studied_at: Utc::now().to_rfc3339(),
                images_analyzed: 1,
            },
            ConsultedSource {
                source_id: "yt:bad2".into(),
                url_or_path: "https://www.youtube.com/watch?v=bad2".into(),
                title: "Michael Levin x Joscha Bach: Collective Intelligence".into(),
                kind: "video".into(),
                studied_at: Utc::now().to_rfc3339(),
                images_analyzed: 1,
            },
        ];
        topic.cards = vec![
            KnowledgeCard {
                id: "good_card".into(),
                subtopic: "curva bezier".into(),
                source_id: "web:good".into(),
                source_url_or_path: "https://docs.blender.org/manual/en/latest/modeling/curves/structure.html".into(),
                source_kind: "article".into(),
                created_at: Utc::now().to_rfc3339(),
                verified_in_blender: true,
                conceptual_reasoning: "Las curvas Bezier moldean mechones anime.".into(),
                gui_workflow: vec![GuiWorkflowStep {
                    step_number: 1,
                    blender_mode: "Edit Mode".into(),
                    action_description: "Usar Alt+S para grosor".into(),
                    shortcuts: vec!["Alt+S".into(), "Ctrl+N".into(), "Shift+F4".into()],
                    ui_controls: vec!["Object Data Properties]},{".into(), "common_mistakes_and_fixes [{".into()],
                    executable_actions: vec![],
                }],
                visual_checks: vec!["Curva visible en viewport".into(), "]}, {".into()],
                common_mistakes_and_fixes: vec![],
                discovered_subtopics: vec!["taper object".into()],
                verified_recipe: vec![],
            },
            KnowledgeCard {
                id: "bad_card_d5".into(),
                subtopic: "render".into(),
                source_id: "yt:bad1".into(),
                source_url_or_path: "https://www.youtube.com/watch?v=bad1".into(),
                source_kind: "video".into(),
                created_at: Utc::now().to_rfc3339(),
                verified_in_blender: false,
                conceptual_reasoning: "D5 Render iluminacion".into(),
                gui_workflow: vec![],
                visual_checks: vec![],
                common_mistakes_and_fixes: vec![],
                discovered_subtopics: vec![],
                verified_recipe: vec![],
            },
        ];
        topic.discovered_subtopics = vec![
            "taper profile".into(),
            "bevel depth".into(),
            "tilt con Ctrl+T".into(),
            "radio con Alt+S".into(),
            "quinto subtema sobrante".into(),
            "Graph Editor keyframes".into(),
        ];
        store.save_atomic().unwrap();

        let report = cleanup_knowledge_v1_to_v2(&mut store, &backup_path).unwrap();
        assert!(backup_path.is_file());
        assert_eq!(report.removed_cards, 1);
        assert_eq!(report.removed_sources, 2);
        assert_eq!(report.kept_cards, 1);

        let clean_topic = &store.doc.topics["cabello_curvas"];
        assert_eq!(clean_topic.cards.len(), 1);
        assert_eq!(clean_topic.cards[0].gui_workflow[0].shortcuts, vec!["Alt+S"]);
        assert_eq!(
            clean_topic.cards[0].gui_workflow[0].ui_controls,
            vec!["Object Data Properties"]
        );
        assert_eq!(clean_topic.cards[0].visual_checks, vec!["Curva visible en viewport"]);
        assert_eq!(clean_topic.discovered_subtopics.len(), 4);

        let _ = fs::remove_dir_all(&dir);
    }
}

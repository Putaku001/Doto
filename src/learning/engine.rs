use crate::brain::json_tolerant::{
    deserialize_hotkeys_or_vec, deserialize_string_or_vec, deserialize_tolerant_string,
    deserialize_tolerant_struct_vec,
};
use crate::brain::planner::{normalize_spanish, FinalExamRequest, PlannedTopic, StudyPlan};
use crate::brain::Brain;
use crate::eyes::Eyes;
use crate::hands::bridge::{
    filter_safe_bridge_calls, BlenderBridge, BridgeToolCall, BRIDGE_TOOLS_PROMPT,
};
use crate::hands::shortcuts::{
    compile_executable_actions, is_blacklisted_hotkey, BLENDER_53_CHEATSHEET,
};
use crate::hands::{GuiAction, Hands, KillSwitch};
use crate::knowledge::{
    GuiWorkflowStep, KnowledgeCard, KnowledgeStore, MistakeAndFix, PracticeResult,
};
use crate::learning::sculptor::{self, CharacterProjectDiagnostic};
use crate::learning::sources::{is_subtopic_relevant, ResearchFetcher, StudyMaterial};
use chrono::Utc;
use serde::Deserialize;
use serde_json::json;
use std::env;
use std::io::{self, Write};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct LearningOptions {
    pub study_only: bool,
    pub max_cycles: Option<usize>,
    pub max_cycles_per_topic: Option<usize>,
    pub max_study_minutes: Option<u64>,
    pub max_practice_retries: usize,
    pub multi_angle_inspection: bool,
}

impl Default for LearningOptions {
    fn default() -> Self {
        let env_minutes = env::var("DOTO_MAX_STUDY_MINUTES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&m| m > 0);
        Self {
            study_only: false,
            max_cycles: None,
            max_cycles_per_topic: None,
            max_study_minutes: env_minutes,
            max_practice_retries: 2,
            multi_angle_inspection: true,
        }
    }
}

#[derive(Debug, Deserialize)]
struct LlmKnowledgeCard {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    conceptual_reasoning: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    gui_workflow: Vec<LlmWorkflowStep>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    visual_checks: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    common_mistakes_and_fixes: Vec<LlmMistake>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    discovered_subtopics: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    practice_summary: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    verified_recipe: Vec<BridgeToolCall>,
}

#[derive(Debug, Deserialize)]
struct LlmWorkflowStep {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    blender_mode: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    action_description: String,
    #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
    shortcuts: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
    ui_controls: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LlmMistake {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    mistake: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    visual_symptom: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    manual_fix: String,
}

pub struct LearningEngine<'a> {
    pub brain: &'a Brain,
    pub eyes: &'a Eyes,
    pub hands: &'a Hands,
    pub bridge: &'a BlenderBridge,
    pub store: &'a mut KnowledgeStore,
    pub fetcher: ResearchFetcher,
}

impl<'a> LearningEngine<'a> {
    pub fn new(
        brain: &'a Brain,
        eyes: &'a Eyes,
        hands: &'a Hands,
        bridge: &'a BlenderBridge,
        store: &'a mut KnowledgeStore,
    ) -> Result<Self, String> {
        let fetcher = ResearchFetcher::new()?;
        Ok(Self {
            brain,
            eyes,
            hands,
            bridge,
            store,
            fetcher,
        })
    }

    /// Runs the autonomous continuous closed-loop learning session (Study -> Discovery -> Hands Practice -> Eyes Validation).
    /// Immortal overnight loop: recoverable errors in study, persistence, or Blender practice are caught,
    /// logged with `[WARN]`, saved, and skipped cleanly so ONLY Ctrl+C, cursor `(0,0)` kill-switch,
    /// or clean completion of `max_cycles` can stop execution.
    pub fn run_study_plan(&mut self, plan: &StudyPlan, opts: &LearningOptions) -> Result<(), String> {
        if plan.topics.is_empty() {
            return Err("El plan de estudio no contiene temas.".to_string());
        }

        self.store.set_active_goal(&plan.goal);
        for topic in &plan.topics {
            self.store.ensure_topic(topic);
        }
        if let Err(e) = self.store.save_atomic() {
            emit_warn(&format!("no se pudo guardar estado inicial ({e})"));
        }

        // Resolve finite study budget when a Final Exam (e.g. Frieren) is scheduled:
        // default max 3 cycles per topic (e.g. 15 clean cycles) OR max 180 minutes (DOTO_MAX_STUDY_MINUTES).
        let effective_cycles_per_topic = opts
            .max_cycles_per_topic
            .or_else(|| plan.final_exam.as_ref().map(|_| 3));
        let budget_from_topics = effective_cycles_per_topic.map(|per| per * plan.topics.len());
        let effective_max_cycles = match (opts.max_cycles, budget_from_topics) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let effective_study_minutes = opts
            .max_study_minutes
            .or_else(|| plan.final_exam.as_ref().map(|_| 180));
        let deadline = effective_study_minutes.map(|m| Instant::now() + Duration::from_secs(m * 60));

        println!();
        println!("Meta activa : {}", plan.goal);
        println!("Nivel       : {}", plan.level);
        println!("Fuentes     : {}", plan.sources.summary_es());
        println!(
            "Modo        : {}",
            if opts.study_only {
                "Solo estudio (sin mover teclado/mouse)"
            } else {
                "Bucle cerrado completo (Estudio + Manos en Blender + Ojos)"
            }
        );
        if let Some(ref exam) = plan.final_exam {
            println!(
                "Prueba final: {} (automatica tras max {} ciclos o {} min de estudio)",
                exam.character_name,
                effective_max_cycles.unwrap_or(15),
                effective_study_minutes.unwrap_or(180)
            );
        }
        println!("Temario ({} areas):", plan.topics.len());
        for (i, t) in plan.topics.iter().enumerate() {
            let pct = self
                .store
                .doc
                .topics
                .get(&t.id)
                .map(|tk| tk.mastery_pct)
                .unwrap_or(0.0);
            println!(
                "  {}. {} ({}) -> {:.0}% | subtemas: {}",
                i + 1,
                t.id,
                t.name,
                pct,
                t.subtopics.len()
            );
        }
        println!("Pulsa Ctrl+C o mueve el cursor a (0,0) para detener limpiamente.");
        println!();

        let brain = self.brain;
        let eyes = self.eyes;
        let hands = self.hands;
        let bridge = self.bridge;
        let fetcher = self.fetcher.clone();
        let kill_switch = hands.kill_switch().clone();
        let mut channel_cursor: usize = 0;

        let stats = drive_resilient_loop_with_deadline(
            &plan.topics,
            effective_max_cycles,
            deadline,
            &kill_switch,
            self.store,
            |_cycle_idx, topic, store| {
                let cursor = channel_cursor;
                channel_cursor = channel_cursor.wrapping_add(1);
                let mut iter_engine = LearningEngine {
                    brain,
                    eyes,
                    hands,
                    bridge,
                    store,
                    fetcher: fetcher.clone(),
                };
                iter_engine.run_single_cycle(plan, topic, cursor, opts)
            },
        );

        if let Err(e) = self.store.save_atomic() {
            eprintln!("[WARN] error guardando estado final de conocimiento: {e}");
        }

        // Automatically transition into cumulative Final Exam once study budget finishes
        if let Some(ref exam_req) = plan.final_exam {
            if !stats.stopped_by_kill_switch && !self.hands.kill_switch().is_triggered() {
                println!();
                println!("==================================================================");
                println!(
                    "  FASE DE ESTUDIO COMPLETADA ({} ciclos, {} exitosos, {} omitidos)",
                    stats.iterations_run, stats.succeeded, stats.skipped_with_warn
                );
                println!(
                    "  Dominio global acumulado: {:.1}% | Fuentes: {} | Practicas: {}",
                    self.store.doc.overall_mastery_pct,
                    self.store.doc.total_sources_studied,
                    self.store.doc.total_gui_practices
                );
                println!(
                    "  Transicionando automaticamente a PRUEBA FINAL: {}...",
                    exam_req.character_name
                );
                println!("==================================================================");
                let _ = io::stdout().flush();

                if let Err(e) = self.run_final_exam_now(exam_req) {
                    eprintln!("[WARN] error durante la prueba final de {}: {e}", exam_req.character_name);
                }
            }
        }
        Ok(())
    }

    /// Runs the autonomous zero-hardcode V.Art.3.2.1 Character Sculptor project directly
    /// (used automatically after bounded study or directly via `modela a <personaje>` / `prueba <personaje>`).
    pub fn run_final_exam_now(
        &mut self,
        req: &FinalExamRequest,
    ) -> Result<CharacterProjectDiagnostic, String> {
        self.run_final_exam_with_refs(req, None)
    }

    pub fn run_final_exam_with_refs(
        &mut self,
        req: &FinalExamRequest,
        manifest: Option<&crate::v_art::multi_ref::MultiRefManifest>,
    ) -> Result<CharacterProjectDiagnostic, String> {
        sculptor::run_character_project_with_refs(
            req,
            manifest,
            self.brain,
            self.eyes,
            self.bridge,
            self.hands.kill_switch(),
            self.store,
            &self.fetcher,
        )
    }

    /// Runs an isolated progressive V.Art anatomical/technical training module (`train art <module>`).
    pub fn run_art_training_now(
        &mut self,
        module: crate::v_art::trainer::TrainingModule,
    ) -> Result<crate::v_art::trainer::TrainingSessionReport, String> {
        let mut err_mem = crate::v_art::error_memory::ArtErrorMemory::open_default()?;
        crate::v_art::trainer::run_art_training_module(
            module,
            Some(self.brain),
            self.eyes,
            self.bridge,
            self.hands.kill_switch(),
            self.store,
            &mut err_mem,
            &self.fetcher,
            true,
        )
    }

    fn run_single_cycle(
        &mut self,
        plan: &StudyPlan,
        topic: &PlannedTopic,
        channel_cursor: usize,
        opts: &LearningOptions,
    ) -> Result<(), String> {
        let subtopic = self
            .store
            .doc
            .topics
            .get(&topic.id)
            .map(|t| t.next_subtopic())
            .unwrap_or_else(|| topic.name.clone());

        let cur_pct = self.topic_pct(&topic.id);
        emit_progress(&topic.id, cur_pct, &format!("investigando: {subtopic}"));

        // 1. Acquire material from enabled real research channels (Inbox -> Web/Article -> YouTube)
        let material = match self.acquire_source(topic, &subtopic, plan, channel_cursor) {
            Ok(m) => m,
            Err(e) => {
                // Brief interruptible pause to avoid tight spinning when offline
                let _ = self.hands.wait_ms(1000);
                return Err(format!("sin fuente nueva para '{subtopic}' ({e})"));
            }
        };

        // 2. Multimodal Brain synthesis (STRICT zero-Python guardrail enforced inside Brain)
        let img_count = material.images.len();
        let (card, practice_summary) =
            self.synthesize_knowledge_card(topic, &subtopic, &material)?;

        // 3. Persist card + dynamically discovered subtopics (rises on study, drops on new subtopics)
        let delta = self.store.record_study_card(
            &topic.id,
            card.clone(),
            &material.title,
            img_count,
        )?;

        if !delta.new_subtopics.is_empty() {
            emit_progress(
                &topic.id,
                delta.after_study_pct,
                &format!(
                    "leyendo: {} ({}, {} img) | +{} subtemas nuevos -> {:.0}%",
                    subtopic,
                    material.kind,
                    img_count,
                    delta.new_subtopics.len(),
                    delta.after_discovery_pct
                ),
            );
        } else {
            emit_progress(
                &topic.id,
                delta.after_discovery_pct,
                &format!(
                    "leyendo: {} ({}, {} img) [concepto absorbido]",
                    subtopic, material.kind, img_count
                ),
            );
        }

        // 4. Hands-on practice in Blender + Eyes visual validation
        if !opts.study_only {
            if self.hands.kill_switch().is_triggered() {
                return Ok(());
            }
            if self.hands.is_blender_running() {
                if let Err(e) =
                    self.run_practice_with_validation(topic, &card, &practice_summary, opts)
                {
                    if self.hands.kill_switch().is_triggered() {
                        return Err(e);
                    }
                    emit_warn(&e);
                    self.store.rotate_topic_subtopic(&topic.id);
                    let _ = self.store.save_atomic();
                }
            } else {
                emit_progress(
                    &topic.id,
                    self.topic_pct(&topic.id),
                    "Blender no detectado abierto; practica omitida (solo estudio)",
                );
            }
        }

        Ok(())
    }

    /// Runs a standalone hands-on practice session in Blender for a specific topic (CLI `practicar <tema>`).
    pub fn practice_topic_now(&mut self, topic: &PlannedTopic, opts: &LearningOptions) -> Result<(), String> {
        self.store.ensure_topic(topic);
        if !self.hands.is_blender_running() {
            return Err(
                "Blender no esta abierto. Abre Blender (o inicia con doto_start.ps1) para practicar."
                    .to_string(),
            );
        }

        let card = self
            .store
            .doc
            .topics
            .get(&topic.id)
            .and_then(|t| t.cards.last().cloned())
            .unwrap_or_else(|| KnowledgeCard {
                id: format!("practice_{}", Utc::now().timestamp()),
                subtopic: topic.subtopics.first().cloned().unwrap_or_else(|| topic.name.clone()),
                source_id: "practice:direct".to_string(),
                source_url_or_path: "sesion_practica_directa".to_string(),
                source_kind: "practice".to_string(),
                created_at: Utc::now().to_rfc3339(),
                verified_in_blender: false,
                conceptual_reasoning: topic.description.clone(),
                gui_workflow: vec![],
                visual_checks: vec![format!(
                    "Cambio visible y limpio correspondiente a: {}",
                    topic.practice_goal
                )],
                common_mistakes_and_fixes: vec![],
                discovered_subtopics: vec![],
                verified_recipe: vec![],
            });

        self.run_practice_with_validation(topic, &card, &topic.practice_goal, opts)
    }

    fn acquire_source(
        &mut self,
        topic: &PlannedTopic,
        subtopic: &str,
        plan: &StudyPlan,
        cursor: usize,
    ) -> Result<StudyMaterial, String> {
        // Always study local study_inbox items first if enabled and unseen files exist
        if plan.sources.inbox {
            if let Some(inbox_mat) = self.fetcher.fetch_next_inbox(self.store) {
                return Ok(inbox_mat);
            }
        }

        let want_web = plan.sources.web || plan.sources.articles;
        let want_video = plan.sources.videos && self.fetcher.has_yt_dlp();

        // Rotate between Web/Articles and YouTube Videos when both are enabled
        let try_video_first = match (want_web, want_video) {
            (true, true) => cursor % 2 == 1,
            (false, true) => true,
            _ => false,
        };

        if try_video_first {
            match self.fetcher.fetch_youtube_video(
                &topic.id,
                &topic.video_queries,
                subtopic,
                self.store,
                self.hands.kill_switch(),
            ) {
                Ok(v) => return Ok(v),
                Err(video_err) => {
                    if want_web {
                        return self.fetcher.fetch_web_or_article(
                            &topic.id,
                            &topic.seed_urls,
                            &topic.search_queries,
                            subtopic,
                            plan.sources.images,
                            self.store,
                        );
                    }
                    return Err(video_err);
                }
            }
        }

        if want_web {
            match self.fetcher.fetch_web_or_article(
                &topic.id,
                &topic.seed_urls,
                &topic.search_queries,
                subtopic,
                plan.sources.images,
                self.store,
            ) {
                Ok(w) => return Ok(w),
                Err(web_err) => {
                    if want_video {
                        return self.fetcher.fetch_youtube_video(
                            &topic.id,
                            &topic.video_queries,
                            subtopic,
                            self.store,
                            self.hands.kill_switch(),
                        );
                    }
                    return Err(web_err);
                }
            }
        }

        Err("No hay canales de investigacion habilitados con material nuevo.".to_string())
    }

    fn synthesize_knowledge_card(
        &self,
        topic: &PlannedTopic,
        subtopic: &str,
        material: &StudyMaterial,
    ) -> Result<(KnowledgeCard, String), String> {
        let system_prompt = format!(
            "Eres el Cerebro multimodal de Doto v3, un artista 3D autonomo aprendiendo Blender 5.3. Traduce lo estudiado a pasos reales de interfaz y una `verified_recipe` de llamadas JSON-RPC IPC (CERO codigo Python) para practicar exactamente la tecnica del articulo/video en el viewport.\n{BRIDGE_TOOLS_PROMPT}\n{BLENDER_53_CHEATSHEET}"
        );

        let user_prompt = format!(
            "Tema: {} ({}) | Subtema: {}\n\
             Fuente ({}): {} [{}]\n\
             Imagenes tecnicas adjuntas: {}\n\n\
             CONTENIDO ESTUDIADO:\n{}\n\n\
             Extrae una ficha BREVE en JSON compacto con `verified_recipe` (2 a 5 llamadas IPC concretas que demuestren esta tecnica en Blender, p.ej. curva con bevel_depth/taper, edit_mesh_region, toon shader o armature):\n\
             {{\"conceptual_reasoning\":\"2 frases max\",\"gui_workflow\":[{{\"blender_mode\":\"Edit Mode\",\"action_description\":\"paso breve\",\"shortcuts\":[\"Tab\",\"E\"],\"ui_controls\":[\"3D Viewport\"]}}],\"visual_checks\":[\"que comprobar en viewport\"],\"common_mistakes_and_fixes\":[{{\"mistake\":\"error comun\",\"visual_symptom\":\"sintoma visual\",\"manual_fix\":\"arreglo manual en GUI\"}}],\"discovered_subtopics\":[\"nuevo subtema 1\"],\"practice_summary\":\"4-6 palabras\",\"verified_recipe\":[{{\"method\":\"create_mesh_part\",\"params\":{{\"name\":\"demo\",\"primitive\":\"uv_sphere\",\"location\":[0,0,0.8],\"scale\":[0.8,0.8,0.8]}}}}]}}",
            topic.id,
            topic.name,
            subtopic,
            material.kind,
            material.title,
            material.url_or_path,
            material.images.len(),
            material.text
        );

        let llm: LlmKnowledgeCard =
            self.brain
                .chat_json(&system_prompt, &user_prompt, &material.images, 1500)?;

        let mut workflow: Vec<GuiWorkflowStep> = llm
            .gui_workflow
            .into_iter()
            .enumerate()
            .map(|(i, s)| GuiWorkflowStep {
                step_number: i + 1,
                blender_mode: if s.blender_mode.trim().is_empty() {
                    "Edit Mode".to_string()
                } else {
                    s.blender_mode.trim().to_string()
                },
                action_description: s.action_description.trim().to_string(),
                shortcuts: s
                    .shortcuts
                    .into_iter()
                    .filter(|k| !is_blacklisted_hotkey(k))
                    .collect(),
                ui_controls: s.ui_controls,
                executable_actions: vec![],
            })
            .filter(|s| !s.action_description.is_empty())
            .collect();

        // Mandatory executable_actions compiler: NEVER leave executable_actions empty!
        let compiled_actions =
            compile_executable_actions(&topic.id, subtopic, &workflow, &topic.practice_goal);
        if let Some(first_step) = workflow.first_mut() {
            first_step.executable_actions = compiled_actions;
        } else {
            workflow.push(GuiWorkflowStep {
                step_number: 1,
                blender_mode: "Object Mode / Edit Mode".to_string(),
                action_description: topic.practice_goal.clone(),
                shortcuts: vec!["F3".to_string(), "Tab".to_string()],
                ui_controls: vec!["3D Viewport".to_string()],
                executable_actions: compiled_actions,
            });
        }

        let mistakes: Vec<MistakeAndFix> = llm
            .common_mistakes_and_fixes
            .into_iter()
            .filter(|m| !m.mistake.trim().is_empty())
            .map(|m| MistakeAndFix {
                mistake: m.mistake.trim().to_string(),
                visual_symptom: m.visual_symptom.trim().to_string(),
                manual_fix: m.manual_fix.trim().to_string(),
            })
            .collect();

        let visual_checks = if llm.visual_checks.is_empty() {
            vec![format!(
                "Comprobar visualmente cambio geometrico/UI limpio para '{subtopic}' en el viewport."
            )]
        } else {
            llm.visual_checks
        };

        let discovered_subtopics: Vec<String> = llm
            .discovered_subtopics
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| is_subtopic_relevant(&topic.id, s))
            .take(2)
            .collect();

        let practice_summary = if llm.practice_summary.trim().is_empty() {
            default_practice_label(&topic.id)
        } else {
            llm.practice_summary.trim().to_string()
        };

        let mut verified_recipe = filter_safe_bridge_calls(llm.verified_recipe);
        if verified_recipe.is_empty() {
            verified_recipe = compile_ipc_study_recipe(&topic.id, subtopic, &llm.conceptual_reasoning);
        }

        let card = KnowledgeCard {
            id: format!("card_{}_{}", topic.id, Utc::now().timestamp_millis()),
            subtopic: subtopic.to_string(),
            source_id: material.source_id.clone(),
            source_url_or_path: material.url_or_path.clone(),
            source_kind: material.kind.clone(),
            created_at: Utc::now().to_rfc3339(),
            verified_in_blender: false,
            conceptual_reasoning: llm.conceptual_reasoning.trim().to_string(),
            gui_workflow: workflow,
            visual_checks,
            common_mistakes_and_fixes: mistakes,
            discovered_subtopics,
            verified_recipe,
        };

        Ok((card, practice_summary))
    }

    fn run_practice_with_validation(
        &mut self,
        topic: &PlannedTopic,
        card: &KnowledgeCard,
        practice_summary: &str,
        opts: &LearningOptions,
    ) -> Result<(), String> {
        // v3 Primary path: Live IPC bridge executes real topic/article-specific 3D artist recipes!
        if self.bridge.is_online() {
            return self.run_ipc_practice_with_validation(topic, card, practice_summary, opts);
        }

        // Legacy fallback when Blender is running without bridge\doto_bridge.py
        let mut actions = compile_executable_actions(
            &topic.id,
            &card.subtopic,
            &card.gui_workflow,
            &topic.practice_goal,
        );
        let max_attempts = 1 + opts.max_practice_retries;

        for attempt in 1..=max_attempts {
            self.hands.kill_switch().check()?;

            emit_progress(
                &topic.id,
                self.topic_pct(&topic.id),
                &format!(
                    "practicando en Blender: {practice_summary}{}",
                    if attempt > 1 {
                        format!(" (reintento {}/{})", attempt - 1, opts.max_practice_retries)
                    } else {
                        String::new()
                    }
                ),
            );

            // Prepare clean viewport & capture BEFORE frame
            if attempt == 1 {
                if let Err(e) = self.hands.reset_practice_scene() {
                    if self.hands.kill_switch().is_triggered() {
                        return Err(e);
                    }
                    emit_warn(&format!("no se pudo enfocar/reiniciar Blender ({e})"));
                    return Ok(());
                }
            } else {
                self.hands.focus_blender()?;
            }

            let before = self
                .eyes
                .capture_viewport(&format!("{}_before_a{attempt}", topic.id))?;

            // Execute manual GUI workflow in Blender
            if let Err(e) = self.hands.execute_sequence(&actions) {
                emit_progress(
                    &topic.id,
                    self.topic_pct(&topic.id),
                    &format!("practica interrumpida por seguridad ({e})"),
                );
                return Err(e);
            }

            self.hands.wait_ms(300)?;
            let after = self
                .eyes
                .capture_viewport(&format!("{}_after_a{attempt}", topic.id))?;

            // Multi-angle inspection (Numpad1, Numpad3, Numpad7, 3/4) on primary attempt
            let multi_opt = if opts.multi_angle_inspection && attempt == 1 {
                self.eyes
                    .capture_multi_angle(self.hands, &format!("{}_ang", topic.id))
                    .ok()
            } else {
                None
            };

            let extra_refs: Vec<&_> = match &multi_opt {
                Some(m) => vec![&m.front, &m.three_quarter],
                None => vec![],
            };

            let critique = self.eyes.visual_critique(
                self.brain,
                &before,
                &after,
                &extra_refs,
                &card.visual_checks,
                &format!("{} — {}", practice_summary, topic.practice_goal),
            )?;

            let result = PracticeResult {
                timestamp: Utc::now().to_rfc3339(),
                card_id: card.id.clone(),
                subtopic: card.subtopic.clone(),
                score: critique.score,
                approved: critique.approved,
                attempts: attempt,
                observed_changes: critique.observed_changes.clone(),
                defects: critique.defects.clone(),
                manual_fix_applied: critique.suggested_manual_fix.clone(),
                pixel_change_ratio: critique.pixel_change_ratio,
            };

            let delta = self.store.record_practice_result(&topic.id, result)?;

            if critique.approved {
                emit_progress(
                    &topic.id,
                    delta.after_pct,
                    &format!("ojos OK: validacion visual {:.2}", critique.score),
                );
                return Ok(());
            } else {
                let defect = critique
                    .defects
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "ajuste manual insuficiente".to_string());
                emit_progress(
                    &topic.id,
                    delta.after_pct,
                    &format!(
                        "ojos detectan error ({:.2}): {} -> bajando a {:.0}%",
                        critique.score, defect, delta.after_pct
                    ),
                );

                // Prepare manual retry sequence using Eyes' suggested fix or a fallback stronger visible transformation
                if attempt < max_attempts {
                    if !critique.retry_actions.is_empty() {
                        let mut retry = vec![GuiAction::FocusBlender];
                        retry.extend(critique.retry_actions);
                        retry.push(GuiAction::WaitMs { ms: 250 });
                        actions = retry;
                    } else {
                        // Undo and try a clear, high-contrast manual operation for this topic
                        let mut retry = vec![
                            GuiAction::FocusBlender,
                            GuiAction::Hotkey {
                                keys: "Escape".to_string(),
                            },
                            GuiAction::Hotkey {
                                keys: "Ctrl+Z".to_string(),
                            },
                            GuiAction::WaitMs { ms: 200 },
                        ];
                        retry.extend(fallback_retry_actions(&topic.id));
                        actions = retry;
                    }
                }
            }
        }

        Ok(())
    }

    fn run_ipc_practice_with_validation(
        &mut self,
        topic: &PlannedTopic,
        card: &KnowledgeCard,
        practice_summary: &str,
        opts: &LearningOptions,
    ) -> Result<(), String> {
        let recipe = if !card.verified_recipe.is_empty() {
            filter_safe_bridge_calls(card.verified_recipe.clone())
        } else {
            compile_ipc_study_recipe(&topic.id, &card.subtopic, &card.conceptual_reasoning)
        };
        let max_attempts = 1 + opts.max_practice_retries;

        for attempt in 1..=max_attempts {
            self.hands.kill_switch().check()?;
            emit_progress(
                &topic.id,
                self.topic_pct(&topic.id),
                &format!(
                    "practicando en Blender IPC: {practice_summary}{}",
                    if attempt > 1 {
                        format!(" (reintento {}/{})", attempt - 1, opts.max_practice_retries)
                    } else {
                        String::new()
                    }
                ),
            );

            self.bridge.reset_scene()?;
            let before_path = std::path::PathBuf::from("logs")
                .join("captures")
                .join(format!("{}_ipc_before_a{attempt}.jpg", topic.id));
            let before = self
                .bridge
                .capture_viewport_to_file(
                    &before_path,
                    "three_quarter",
                    None,
                    "MATERIAL",
                    true,
                    self.eyes.target_width,
                    640,
                )
                .or_else(|_| {
                    let _ = self
                        .bridge
                        .set_viewport_camera("three_quarter", None, "MATERIAL", true);
                    thread::sleep(Duration::from_millis(240));
                    self.eyes
                        .capture_viewport(&format!("{}_ipc_before_a{attempt}", topic.id))
                })?;

            if let Err(e) = self.bridge.execute_tool_batch(&recipe) {
                if self.hands.kill_switch().is_triggered() {
                    return Err(e);
                }
                emit_warn(&format!("fallo receta IPC ({e})"));
                continue;
            }

            let after_path = std::path::PathBuf::from("logs")
                .join("captures")
                .join(format!("{}_ipc_after_a{attempt}.jpg", topic.id));
            let after = self
                .bridge
                .capture_viewport_to_file(
                    &after_path,
                    "three_quarter",
                    None,
                    "MATERIAL",
                    true,
                    self.eyes.target_width,
                    640,
                )
                .or_else(|_| {
                    let _ = self
                        .bridge
                        .set_viewport_camera("three_quarter", None, "MATERIAL", true);
                    thread::sleep(Duration::from_millis(320));
                    self.eyes
                        .capture_viewport(&format!("{}_ipc_after_a{attempt}", topic.id))
                })?;

            let extra_frame = if opts.multi_angle_inspection {
                let front_path = std::path::PathBuf::from("logs")
                    .join("captures")
                    .join(format!("{}_ipc_front_a{attempt}.jpg", topic.id));
                self.bridge
                    .capture_viewport_to_file(
                        &front_path,
                        "front",
                        None,
                        "MATERIAL",
                        true,
                        self.eyes.target_width,
                        640,
                    )
                    .ok()
            } else {
                None
            };
            let extra_refs: Vec<&_> = extra_frame.iter().collect();

            let critique = self.eyes.visual_critique(
                self.brain,
                &before,
                &after,
                &extra_refs,
                &card.visual_checks,
                &format!("{} — {}", practice_summary, card.subtopic),
            )?;

            let result = PracticeResult {
                timestamp: Utc::now().to_rfc3339(),
                card_id: card.id.clone(),
                subtopic: card.subtopic.clone(),
                score: critique.score,
                approved: critique.approved,
                attempts: attempt,
                observed_changes: critique.observed_changes.clone(),
                defects: critique.defects.clone(),
                manual_fix_applied: critique.suggested_manual_fix.clone(),
                pixel_change_ratio: critique.pixel_change_ratio,
            };

            let delta = self.store.record_practice_result(&topic.id, result)?;
            if critique.approved {
                emit_progress(
                    &topic.id,
                    delta.after_pct,
                    &format!("ojos OK (IPC): validacion visual {:.2}", critique.score),
                );
                return Ok(());
            } else {
                let defect = critique
                    .defects
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "ajuste visual insuficiente".to_string());
                emit_progress(
                    &topic.id,
                    delta.after_pct,
                    &format!(
                        "ojos detectan error ({:.2}): {} -> bajando a {:.0}%",
                        critique.score, defect, delta.after_pct
                    ),
                );
            }
        }
        Ok(())
    }

    fn topic_pct(&self, topic_id: &str) -> f64 {
        self.store
            .doc
            .topics
            .get(topic_id)
            .map(|t| t.mastery_pct)
            .unwrap_or(0.0)
    }
}

pub fn emit_progress(topic_id: &str, pct: f64, detail: &str) {
    println!("doto> aprendiendo {topic_id}....{pct:.0}%  [{detail}]");
    let _ = io::stdout().flush();
}

pub fn emit_warn(reason: &str) {
    println!("[WARN] paso omitido: {reason} -> continuando con siguiente subtema");
    let _ = io::stdout().flush();
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResilientLoopStats {
    pub iterations_run: usize,
    pub succeeded: usize,
    pub skipped_with_warn: usize,
    pub stopped_by_kill_switch: bool,
}

/// Core immortal overnight loop driver (unbounded deadline convenience wrapper).
pub fn drive_resilient_loop<F>(
    topics: &[PlannedTopic],
    max_cycles: Option<usize>,
    kill_switch: &KillSwitch,
    store: &mut KnowledgeStore,
    run_iteration: F,
) -> ResilientLoopStats
where
    F: FnMut(usize, &PlannedTopic, &mut KnowledgeStore) -> Result<(), String>,
{
    drive_resilient_loop_with_deadline(topics, max_cycles, None, kill_switch, store, run_iteration)
}

/// Core immortal overnight loop driver with optional finite study deadline (`DOTO_MAX_STUDY_MINUTES`).
pub fn drive_resilient_loop_with_deadline<F>(
    topics: &[PlannedTopic],
    max_cycles: Option<usize>,
    deadline: Option<Instant>,
    kill_switch: &KillSwitch,
    store: &mut KnowledgeStore,
    mut run_iteration: F,
) -> ResilientLoopStats
where
    F: FnMut(usize, &PlannedTopic, &mut KnowledgeStore) -> Result<(), String>,
{
    let mut stats = ResilientLoopStats::default();
    if topics.is_empty() {
        return stats;
    }

    let mut cycle_idx: usize = 0;
    loop {
        if kill_switch.is_triggered() {
            println!("doto> sesion pausada limpiamente por kill-switch. Conocimiento guardado.");
            let _ = io::stdout().flush();
            stats.stopped_by_kill_switch = true;
            break;
        }
        if let Some(limit) = max_cycles {
            if cycle_idx >= limit {
                break;
            }
        }
        if let Some(end_at) = deadline {
            if Instant::now() >= end_at {
                println!(
                    "doto> presupuesto maximo de tiempo de estudio alcanzado. Conocimiento guardado."
                );
                let _ = io::stdout().flush();
                break;
            }
        }

        let topic = &topics[cycle_idx % topics.len()];
        stats.iterations_run += 1;

        match run_iteration(cycle_idx, topic, store) {
            Ok(()) => {
                stats.succeeded += 1;
            }
            Err(err) => {
                if kill_switch.is_triggered() {
                    println!(
                        "doto> sesion pausada limpiamente por kill-switch. Conocimiento guardado."
                    );
                    let _ = io::stdout().flush();
                    stats.stopped_by_kill_switch = true;
                    break;
                }
                emit_warn(&err);
                stats.skipped_with_warn += 1;
                store.rotate_topic_subtopic(&topic.id);
                if let Err(save_err) = store.save_atomic() {
                    eprintln!("[WARN] no se pudo guardar estado tras omitir paso: {save_err}");
                }
            }
        }

        cycle_idx += 1;
    }

    stats
}

fn default_practice_label(topic_id: &str) -> String {
    match normalize_spanish(topic_id).as_str() {
        "vertices" => "extrusion y moldeado de malla en Blender".to_string(),
        "topologia_facial" => "moldeado de cabeza anime con edit_mesh_region".to_string(),
        "curvas_y_cabello" => "mechon curvo 3D con bevel_depth y taper".to_string(),
        "sculpt_y_anatomia" => "esculpido parametrico con SUBSURF".to_string(),
        "toon_shader_ui" => "Toon Shader ColorRamp + contorno invertido".to_string(),
        "rigging_y_expresiones" => "Armature y parentado real de huesos".to_string(),
        _ => "practica de modelado real via puente IPC".to_string(),
    }
}

/// Compiles a real Blender IPC practice recipe aligned to the studied subtopic (NO cloned SendInput macros!).
pub fn compile_ipc_study_recipe(
    topic_id: &str,
    subtopic: &str,
    reasoning: &str,
) -> Vec<BridgeToolCall> {
    let probe = normalize_spanish(&format!("{topic_id} {subtopic} {reasoning}"));

    if probe.contains("cabello")
        || probe.contains("curva")
        || probe.contains("bezier")
        || probe.contains("mechon")
        || probe.contains("taper")
        || probe.contains("tilt")
    {
        return vec![
            BridgeToolCall {
                method: "create_hair_strand".into(),
                params: json!({
                    "name": "study_hair_strand",
                    "points": [
                        [0.0, 0.0, 1.4, 1.0, 10.0],
                        [0.35, -0.15, 1.0, 1.1, 25.0],
                        [0.52, -0.05, 0.55, 0.72, 15.0],
                        [0.44, 0.05, 0.12, 0.12, 0.0]
                    ],
                    "bevel_depth": 0.085,
                    "ribbon_flatness": 0.45,
                    "taper_tip": true,
                    "mirror_x": true
                }),
            },
            BridgeToolCall {
                method: "create_toon_material".into(),
                params: json!({
                    "name": "StudyHairToon",
                    "base_color": "#B8C4EE",
                    "shadow_color": "#6472A8",
                    "shadow_threshold": 0.44
                }),
            },
            BridgeToolCall {
                method: "assign_material".into(),
                params: json!({ "name": "study_hair_strand", "material": "StudyHairToon" }),
            },
        ];
    }

    if probe.contains("toon")
        || probe.contains("shader")
        || probe.contains("colorramp")
        || probe.contains("solidify")
        || probe.contains("outline")
        || probe.contains("contorno")
    {
        return vec![
            BridgeToolCall {
                method: "create_mesh_part".into(),
                params: json!({
                    "name": "study_toon_sphere",
                    "primitive": "uv_sphere",
                    "location": [0.0, 0.0, 0.8],
                    "scale": [1.1, 1.1, 1.1],
                    "smooth": true
                }),
            },
            BridgeToolCall {
                method: "add_modifier".into(),
                params: json!({ "name": "study_toon_sphere", "modifier_type": "SUBSURF", "levels": 2 }),
            },
            BridgeToolCall {
                method: "create_toon_material".into(),
                params: json!({
                    "name": "StudyToonMat",
                    "base_color": "#D4B8F0",
                    "shadow_color": "#7E5CA8",
                    "shadow_threshold": 0.45
                }),
            },
            BridgeToolCall {
                method: "assign_material".into(),
                params: json!({ "name": "study_toon_sphere", "material": "StudyToonMat" }),
            },
            BridgeToolCall {
                method: "add_inverted_hull_outline".into(),
                params: json!({ "name": "study_toon_sphere", "thickness": 0.018, "color": "#14101A" }),
            },
        ];
    }

    if probe.contains("rig")
        || probe.contains("armature")
        || probe.contains("hueso")
        || probe.contains("weight")
        || probe.contains("shape key")
        || probe.contains("expresion")
    {
        return vec![
            BridgeToolCall {
                method: "create_mesh_part".into(),
                params: json!({
                    "name": "study_rig_body",
                    "primitive": "cylinder",
                    "location": [0.0, 0.0, 0.85],
                    "scale": [0.45, 0.35, 1.6],
                    "smooth": true
                }),
            },
            BridgeToolCall {
                method: "create_armature_and_parent".into(),
                params: json!({
                    "name": "StudyArmature",
                    "bones": [
                        [[0.0, 0.0, 0.05], [0.0, 0.0, 0.85]],
                        [[0.0, 0.0, 0.85], [0.0, 0.0, 1.65]]
                    ],
                    "mesh_name": "study_rig_body"
                }),
            },
        ];
    }

    // Default: real mesh region sculpting + SUBSURF (face topology, vertices, sculpt)
    vec![
        BridgeToolCall {
            method: "create_mesh_part".into(),
            params: json!({
                "name": "study_sculpt_mesh",
                "primitive": "uv_sphere",
                "location": [0.0, 0.0, 0.9],
                "scale": [0.85, 0.80, 1.0],
                "smooth": true
            }),
        },
        BridgeToolCall {
            method: "edit_mesh_region".into(),
            params: json!({
                "name": "study_sculpt_mesh",
                "zone": "chin",
                "operation": "pinch",
                "strength": 0.42,
                "falloff": 0.30
            }),
        },
        BridgeToolCall {
            method: "edit_mesh_region".into(),
            params: json!({
                "name": "study_sculpt_mesh",
                "zone": "chin",
                "operation": "translate",
                "value": [0.0, -0.05, -0.14],
                "falloff": 0.28
            }),
        },
        BridgeToolCall {
            method: "add_modifier".into(),
            params: json!({ "name": "study_sculpt_mesh", "modifier_type": "SUBSURF", "levels": 2 }),
        },
    ]
}

fn fallback_retry_actions(topic_id: &str) -> Vec<GuiAction> {
    match normalize_spanish(topic_id).as_str() {
        "toon_shader_ui" => vec![
            GuiAction::Hotkey {
                keys: "Z".to_string(),
            },
            GuiAction::WaitMs { ms: 200 },
            GuiAction::Hotkey {
                keys: "4".to_string(),
            },
            GuiAction::WaitMs { ms: 250 },
        ],
        _ => vec![
            GuiAction::Hotkey {
                keys: "Tab".to_string(),
            },
            GuiAction::WaitMs { ms: 200 },
            GuiAction::Hotkey {
                keys: "A".to_string(),
            },
            GuiAction::Hotkey {
                keys: "E".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Z".to_string(),
            },
            GuiAction::TypeText {
                text: "1.1".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Enter".to_string(),
            },
            GuiAction::WaitMs { ms: 220 },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::json_tolerant::sanitize_llm_json_value;
    use std::env;
    use std::fs;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_topic(id: &str, subtopics: &[&str]) -> PlannedTopic {
        PlannedTopic {
            id: id.to_string(),
            name: id.to_string(),
            description: format!("Area {id}"),
            subtopics: subtopics.iter().map(|s| s.to_string()).collect(),
            search_queries: vec![],
            video_queries: vec![],
            seed_urls: vec![],
            practice_goal: format!("Practicar {id}"),
        }
    }

    #[test]
    fn llm_knowledge_card_deserializes_stringified_shortcuts_and_checks() {
        let raw = r#"{
            "conceptual_reasoning": "Control de flujo en Edit Mode.",
            "gui_workflow": "[{\"blender_mode\":\"Edit Mode\",\"action_description\":\"Entrar y deshacer paso\",\"shortcuts\":\"[\\\"Tab\\\",\\\"Ctrl+Alt+Z\\\"]\",\"ui_controls\":\"3D Viewport, Outliner\"}]",
            "visual_checks": "[\"Malla limpia sin huecos\"]",
            "common_mistakes_and_fixes": [],
            "discovered_subtopics": "[\"edge loops\",\"poles\"]",
            "practice_summary": "Loop cut y extrusion"
        }"#;

        let val: serde_json::Value = serde_json::from_str(raw).unwrap();
        let clean = sanitize_llm_json_value(val);
        let card: LlmKnowledgeCard = serde_json::from_value(clean).unwrap();

        assert_eq!(card.gui_workflow.len(), 1);
        assert_eq!(card.gui_workflow[0].shortcuts, vec!["Tab", "Ctrl+Alt+Z"]);
        assert_eq!(
            card.gui_workflow[0].ui_controls,
            vec!["3D Viewport", "Outliner"]
        );
        assert_eq!(card.visual_checks, vec!["Malla limpia sin huecos"]);
        assert_eq!(card.discovered_subtopics, vec!["edge loops", "poles"]);
    }

    #[test]
    fn resilient_loop_continues_to_next_areas_after_iteration_error() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_resilient_loop_{nanos}"));
        let mut store = KnowledgeStore::load_or_create(
            dir.join("doto_knowledge.json"),
            dir.join("seen_sources.json"),
        )
        .unwrap();

        let topics = vec![
            make_topic("vertices", &["extrusion", "merge"]),
            make_topic("topologia_facial", &["edge loops ojos"]),
            make_topic("curvas_y_cabello", &["bezier hair"]),
        ];
        for t in &topics {
            store.ensure_topic(t);
        }

        let ks = KillSwitch::new_without_cursor(Arc::new(AtomicBool::new(false)));
        let mut visited = Vec::new();

        let stats = drive_resilient_loop(&topics, Some(3), &ks, &mut store, |idx, topic, _| {
            visited.push(topic.id.clone());
            if idx == 0 {
                Err(
                    "invalid type: string \"[\\\"Tab\\\",\\\"Ctrl+Alt+Z\\\"]\", expected a sequence"
                        .to_string(),
                )
            } else {
                Ok(())
            }
        });

        // Area 0 failed, yet the loop MUST NOT abort and MUST execute areas 1 and 2!
        assert_eq!(
            visited,
            vec!["vertices", "topologia_facial", "curvas_y_cabello"]
        );
        assert_eq!(stats.iterations_run, 3);
        assert_eq!(stats.skipped_with_warn, 1);
        assert_eq!(stats.succeeded, 2);
        assert!(!stats.stopped_by_kill_switch);
        // Failed topic's pending queue rotated so next visit tries "merge" instead of looping on "extrusion"
        assert_eq!(
            store.doc.topics["vertices"].pending_subtopics,
            vec!["merge", "extrusion"]
        );
        // State was atomically persisted after the skipped error
        assert!(dir.join("doto_knowledge.json").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resilient_loop_stops_only_when_kill_switch_triggers() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_resilient_ks_{nanos}"));
        let mut store = KnowledgeStore::load_or_create(
            dir.join("doto_knowledge.json"),
            dir.join("seen_sources.json"),
        )
        .unwrap();

        let topics = vec![
            make_topic("vertices", &["extrusion"]),
            make_topic("topologia_facial", &["ojos"]),
            make_topic("curvas_y_cabello", &["bezier"]),
        ];
        for t in &topics {
            store.ensure_topic(t);
        }

        let ks = KillSwitch::new_without_cursor(Arc::new(AtomicBool::new(false)));
        let ks_clone = ks.clone();
        let mut visited = Vec::new();

        let stats = drive_resilient_loop(&topics, None, &ks, &mut store, |idx, topic, _| {
            visited.push(topic.id.clone());
            if idx == 1 {
                ks_clone.trigger();
                return Err("Kill-switch activado".to_string());
            }
            Ok(())
        });

        assert_eq!(visited, vec!["vertices", "topologia_facial"]);
        assert!(stats.stopped_by_kill_switch);
        assert_eq!(stats.skipped_with_warn, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}

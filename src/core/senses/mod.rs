//! **Live GPU Senses (`src/core/senses/`)**
//!
//! Pure, non-reasoning, hallucination-free sensory observation stream:
//! combines hardware GPU vision (`vision_gpu.rs`) + timestamped audio (`audio_gpu.rs`)
//! into structured `SensoryEvent` records consumed by the deterministic Rust Causal Mind.

pub mod audio_gpu;
pub mod gpu_profile;
pub mod vision_gpu;

use crate::core::bootstrap::resolve_runtime_asset;
use audio_gpu::{parse_timestamped_captions, AudioGpuEngine, AudioSegment};
use gpu_profile::{detect_gpu_profile, GpuSenseProfile};
use image::RgbImage;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use vision_gpu::{
    capture_screen_rgb_in_memory, stream_video_frames_in_memory, VisionGpuEngine, VisualObservation,
};

/// Pure sensory observation emitted by GPU Vision + Audio.
/// Senses NEVER reason or speculate; they report only measured observations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensoryEvent {
    pub timestamp_ms: u64,
    pub visual_diff: f32,
    pub silhouette_bbox: Option<[f32; 4]>,
    pub motion_vector: [f32; 2],
    pub ocr_tokens: Vec<String>,
    pub detected_action: Option<String>,
    pub audio_phrase: Option<String>,
    pub confidence: f32,
}

pub struct LiveSenses {
    pub runtime_dir: PathBuf,
    pub profile: GpuSenseProfile,
    pub vision: VisionGpuEngine,
    pub audio: AudioGpuEngine,
}

impl LiveSenses {
    pub fn initialize(runtime_dir: impl AsRef<Path>) -> Self {
        let dir = runtime_dir.as_ref().to_path_buf();
        let profile = detect_gpu_profile();
        let vision = VisionGpuEngine::new(&dir, profile.clone());
        let audio = AudioGpuEngine::new(&dir);
        Self {
            runtime_dir: dir,
            profile,
            vision,
            audio,
        }
    }

    /// Captures a live desktop/viewport frame in memory (zero temp files) and analyzes it.
    pub fn observe_live_screen(&mut self, timestamp_ms: u64, hint_tokens: &[String]) -> Result<SensoryEvent, String> {
        let frame = capture_screen_rgb_in_memory(self.profile.capture_width)?;
        let obs = self.vision.analyze_frame(timestamp_ms, &frame, hint_tokens);
        Ok(SensoryEvent {
            timestamp_ms: obs.timestamp_ms,
            visual_diff: obs.visual_diff,
            silhouette_bbox: obs.silhouette_bbox,
            motion_vector: obs.motion_vector,
            ocr_tokens: obs.ocr_tokens,
            detected_action: obs.detected_action,
            audio_phrase: None,
            confidence: obs.confidence,
        })
    }

    /// Analyzes an in-memory frame pair (before/after an action) to measure exact visual outcome.
    pub fn measure_frame_pair(
        &mut self,
        before: &RgbImage,
        after: &RgbImage,
        hint_tokens: &[String],
    ) -> SensoryEvent {
        self.vision.reset_stream_state();
        let _ = self.vision.analyze_frame(0, before, &[]);
        let obs = self.vision.analyze_frame(1000, after, hint_tokens);
        SensoryEvent {
            timestamp_ms: obs.timestamp_ms,
            visual_diff: obs.visual_diff,
            silhouette_bbox: obs.silhouette_bbox,
            motion_vector: obs.motion_vector,
            ocr_tokens: obs.ocr_tokens,
            detected_action: obs.detected_action,
            audio_phrase: None,
            confidence: obs.confidence,
        }
    }

    /// Streams a video (local file or direct media URL) through GPU Vision + Audio in RAM
    /// and aligns observations with timestamped speech into `SensoryEvent`s.
    pub fn observe_video_stream(
        &mut self,
        video_source: &str,
        caption_vtt: Option<&str>,
        max_frames: usize,
    ) -> Result<Vec<SensoryEvent>, String> {
        let ffmpeg = resolve_runtime_asset(&self.runtime_dir, "ffmpeg")
            .ok_or_else(|| "ffmpeg no disponible en runtime/ ni PATH".to_string())?;

        self.vision.reset_stream_state();
        let frames = stream_video_frames_in_memory(&ffmpeg, video_source, &self.profile, max_frames)?;
        let mut visual_obs = Vec::with_capacity(frames.len());
        for (ts_ms, img) in &frames {
            visual_obs.push(self.vision.analyze_frame(*ts_ms, img, &[]));
        }

        let audio_segs = if let Some(vtt) = caption_vtt {
            parse_timestamped_captions(vtt)
        } else if let Ok(pcm) = audio_gpu::stream_audio_pcm_in_memory(&ffmpeg, video_source, 30) {
            let chunk_len = audio_gpu::WHISPER_SAMPLE_RATE * 5;
            let mut segs = Vec::new();
            for (idx, chunk) in pcm.chunks(chunk_len).enumerate() {
                if let Some(seg) = self.audio.analyze_pcm_window((idx as u64) * 5000, chunk) {
                    segs.push(seg);
                }
            }
            segs
        } else {
            Vec::new()
        };

        Ok(align_vision_and_audio(&visual_obs, &audio_segs))
    }
}

/// Aligns visual observations and timestamped audio phrases strictly by temporal overlap.
pub fn align_vision_and_audio(
    visuals: &[VisualObservation],
    audios: &[AudioSegment],
) -> Vec<SensoryEvent> {
    if visuals.is_empty() && !audios.is_empty() {
        return audios
            .iter()
            .map(|a| SensoryEvent {
                timestamp_ms: a.start_ms,
                visual_diff: 0.0,
                silhouette_bbox: None,
                motion_vector: [0.0, 0.0],
                ocr_tokens: extract_keywords_from_phrase(&a.phrase),
                detected_action: None,
                audio_phrase: Some(a.phrase.clone()),
                confidence: a.confidence,
            })
            .collect();
    }

    visuals
        .iter()
        .map(|v| {
            let matched_audio = audios.iter().find(|a| {
                v.timestamp_ms >= a.start_ms.saturating_sub(1500)
                    && v.timestamp_ms <= a.end_ms.saturating_add(1500)
            });

            let mut ocr_tokens = v.ocr_tokens.clone();
            if let Some(a) = matched_audio {
                for kw in extract_keywords_from_phrase(&a.phrase) {
                    if !ocr_tokens.iter().any(|x| x.eq_ignore_ascii_case(&kw)) {
                        ocr_tokens.push(kw);
                    }
                }
            }

            let confidence = match matched_audio {
                Some(a) => ((v.confidence + a.confidence) * 0.5).clamp(0.1, 0.99),
                None => v.confidence,
            };

            SensoryEvent {
                timestamp_ms: v.timestamp_ms,
                visual_diff: v.visual_diff,
                silhouette_bbox: v.silhouette_bbox,
                motion_vector: v.motion_vector,
                ocr_tokens,
                detected_action: v.detected_action.clone(),
                audio_phrase: matched_audio.map(|a| a.phrase.clone()),
                confidence,
            }
        })
        .collect()
}

fn extract_keywords_from_phrase(phrase: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in phrase.split_whitespace() {
        let clean = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '+' && c != '_' && c != '-');
        if clean.len() >= 4 && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(clean)) {
            out.push(clean.to_string());
        }
        if out.len() >= 6 {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_visual_observations_with_timestamped_audio_purely() {
        let visuals = vec![VisualObservation {
            timestamp_ms: 4200,
            visual_diff: 0.14,
            embedding_delta: 0.11,
            silhouette_bbox: Some([0.2, 0.1, 0.8, 0.9]),
            motion_vector: [0.04, -0.02],
            ocr_tokens: vec!["Ctrl+R".to_string()],
            detected_action: Some("ocr_command:Ctrl+R".to_string()),
            confidence: 0.85,
        }];
        let audios = parse_timestamped_captions(
            "WEBVTT\n\n00:00:03.000 --> 00:00:06.000\nPress Ctrl+R to add a clean edge loop around the socket.\n",
        );
        let events = align_vision_and_audio(&visuals, &audios);
        assert_eq!(events.len(), 1);
        assert!(events[0].audio_phrase.as_deref().unwrap().contains("edge loop"));
        assert!(events[0].ocr_tokens.contains(&"Ctrl+R".to_string()));
        assert_eq!(events[0].detected_action.as_deref(), Some("ocr_command:Ctrl+R"));
    }
}

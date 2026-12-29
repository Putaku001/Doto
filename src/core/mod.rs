//! **Doto Core v3.5** — Domain-agnostic autonomous agent substrate (**0% LLM dependency**).
//!
//! Architecture pillars shared across `V.Art`, `V.Pro` (`Code`), Hardware, or any new domain:
//! - [`bootstrap`]: Automatic dependency downloader & verifier into `runtime/` (`ensure_v35_runtime`).
//! - [`senses`]: Real-time GPU Vision (ONNX DirectML/CUDA + FFmpeg hardware stream + live OCR/diff)
//!   and GPU Audio (`whisper-tiny` ONNX), emitting pure non-reasoning `SensoryEvent`s.
//! - [`mind`]: Deterministic 0%-black-box Rust Causal Mind (`CausalGraph` in auditable JSONL).
//! - [`cloud_drive`]: Multi-node Google Drive OAuth 2.0 sync via `.env` using independent `shards/<node_id>.jsonl`.
//! - [`logger`]: Clean file logger (`logs/doto_v35.log`) keeping the console dashboard free of spam.
//! - [`engine_v35`]: Unified closed-loop causal learning + live dashboard runner.

mod atomic_file;
pub mod bootstrap;
pub mod cloud_drive;
pub mod engine_v35;
pub mod imaginator;
pub mod logger;
pub mod mind;
pub mod motor_3d;
pub mod senses;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use crate::cli;
pub use crate::discovery;
pub use crate::hands::KillSwitch;
pub use crate::knowledge::{self, write_json_atomic};

/// Central authoritative version constant for Doto (used across CLI, logs, and exported artifacts).
pub const DOTO_VERSION: &str = "Core.3.9.7-lab";

/// Version tag of the shared domain-agnostic Core substrate (alias of [`DOTO_VERSION`]).
pub const CORE_VERSION: &str = DOTO_VERSION;

/// Domain-agnostic binary self-critique verdict shared across all Doto branches (`V.Art`, `V.Pro.0`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum CoreVerdict {
    #[serde(rename = "SI")]
    Si,
    #[serde(rename = "NO")]
    No,
}

/// Trait implemented by every specialized Doto branch (`V.Art.3.2.1`, reserved `V.Pro.0`, etc.)
/// so `Core` can dispatch commands, report status, and isolate domain capabilities cleanly.
pub trait DomainBranch {
    fn branch_id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn version(&self) -> &'static str;
    fn is_implemented(&self) -> bool;
    fn capabilities(&self) -> &'static [&'static str];
}

/// Domain-agnostic IPC/external tool adapter boundary used by any branch (`BlenderBridge` in `V.Art`,
/// future build/test/LSP adapters in `V.Pro.0`).
pub trait ToolAdapter {
    fn adapter_name(&self) -> &'static str;
    fn endpoint(&self) -> &str;
    fn is_online(&self) -> bool;
    fn invoke(&self, method: &str, params: Value) -> Result<Value, String>;
}

/// Generic correction record contract shared across branches for persistent failure-to-fix learning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrectionSignal {
    pub branch_id: String,
    pub phase_or_stage: String,
    pub context_tag: String,
    pub failing_symptom: String,
    pub param_diff: Value,
    pub initial_score: f32,
    pub resulting_score: f32,
    pub verified_at: String,
}

/// Returns the active branch registry summary (`Core v3.5`, `V.Art`, and reserved `V.Pro.0`).
pub fn registered_branches_summary() -> Vec<String> {
    let art = crate::v_art::VArtBranch;
    let pro = crate::v_pro::VProBranchPlaceholder;
    vec![
        format!("{CORE_VERSION} (Sentidos GPU + Mente Causal 0% LLM + Drive Multi-Nodo)"),
        format!("{} ({})", art.version(), art.display_name()),
        format!("{} ({} - reservado)", pro.version(), pro.display_name()),
    ]
}

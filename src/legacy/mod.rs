//! **Legacy LLM Compatibility Layer (pre-v3.5)**
//!
//! Starting with **Doto Core v3.5**, the main autonomous engine operates 100% without
//! local or cloud LLMs (`llama-server`, Qwen, Gemini, OpenAI).
//!
//! These modules are preserved strictly under `legacy` so historical unit tests and
//! optional manual fallback tooling continue to compile without coupling to `Core v3.5`.

pub use crate::brain;
pub use crate::cerebro;
pub use crate::juez;
pub use crate::maestros;
pub use crate::razonador;

/// Returns a short diagnostic listing the decoupled pre-v3.5 LLM adapters.
pub fn legacy_llm_modules() -> &'static [&'static str] {
    &[
        "brain (llama-server / Qwen3.5-4B HTTP client)",
        "maestros (Gemini / OpenAI cloud adapters)",
        "razonador (v0.7 multi-tier LLM judge)",
    ]
}

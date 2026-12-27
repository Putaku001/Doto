//! **Doto V.Pro.0 (Reserved Branch)** — Engineering & Programming Branch Placeholder.
//!
//! Intentionally left unimplemented in `V.Art.3.2.1`. Reserves clean trait boundaries and
//! branch registration so future coding/engineering capabilities plug into `Core` without
//! refactoring `V.Art` or leaking 3D-specific assumptions into `Core`.

use crate::core::DomainBranch;
use serde::{Deserialize, Serialize};

pub const VPRO_VERSION: &str = "V.Pro.0";

/// Reserved branch descriptor registered with `Core`.
#[derive(Debug, Default, Clone, Copy)]
pub struct VProBranchPlaceholder;

impl DomainBranch for VProBranchPlaceholder {
    fn branch_id(&self) -> &'static str {
        "v.pro"
    }

    fn display_name(&self) -> &'static str {
        "Rama de Ingenieria y Codigo"
    }

    fn version(&self) -> &'static str {
        VPRO_VERSION
    }

    fn is_implemented(&self) -> bool {
        false
    }

    fn capabilities(&self) -> &'static [&'static str] {
        &[]
    }
}

/// Reserved workspace verification boundary for future `V.Pro.0` implementation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VProTaskSpec {
    pub workspace_root: String,
    pub goal: String,
}

pub trait VProWorkspaceAdapter {
    fn check_ready(&self) -> Result<(), String>;
}

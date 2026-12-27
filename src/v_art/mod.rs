//! **Doto V.Art.3.2.1** — Autonomous 3D Artistry Branch.
//!
//! Encapsulates all 3D modeling, anatomical morphology, dual PBR/Toon shading,
//! `bmesh` technical production metrics, multi-reference direction, existence lock,
//! persistent error memory (`knowledge/art_error_memory.json`), and isolated progressive training.

pub mod error_memory;
pub mod multi_ref;
pub mod trainer;

use crate::core::DomainBranch;

pub use crate::eyes;
pub use crate::hands::bridge;
pub use crate::learning::character_research;
pub use crate::learning::sculptor;

pub const VART_VERSION: &str = "V.Art.3.2.1";

#[derive(Debug, Default, Clone, Copy)]
pub struct VArtBranch;

impl DomainBranch for VArtBranch {
    fn branch_id(&self) -> &'static str {
        "v.art"
    }

    fn display_name(&self) -> &'static str {
        "Rama Artistica 3D (Anatomia + PBR/Toon + Entrenamiento)"
    }

    fn version(&self) -> &'static str {
        VART_VERSION
    }

    fn is_implemented(&self) -> bool {
        true
    }

    fn capabilities(&self) -> &'static [&'static str] {
        &[
            "character_research",
            "existence_lock",
            "multi_ref_1_to_10",
            "anatomical_base_mesh",
            "fitted_garments",
            "layered_hair",
            "dual_pbr_toon_shading",
            "bmesh_technical_metrics",
            "art_error_memory",
            "progressive_training",
        ]
    }
}

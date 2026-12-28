//! Concrete universal `DomainAdapter` implementations proving domain independence:
//! - [`sdf_3d::Sdf3dAdapter`]: Procedural 3D Signed Distance Field composition + pure-Rust Surface Nets `.obj` mesh generator.
//! - [`ast_logic::AstLogicAdapter`]: Pure-Rust AST synthesis for math/physics/filter functions exporting `.rs` or `.gd`.

pub mod ast_logic;
pub mod sdf_3d;

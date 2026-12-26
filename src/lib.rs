#![forbid(unsafe_code)]

pub mod cerebro;
pub mod hdc;
pub mod juez;
pub mod maestros;
pub mod malla;
pub mod memoria;
mod operaciones;
pub mod personaje;
pub mod razonador;

pub use cerebro::{Candidato, Cerebro, Creacion, LoteCuracion, ResumenIngesta};
pub use juez::ResultadoEnsamblaje;
pub use maestros::{
    Maestro, MaestroGemini, MaestroOpenAI, RespuestaMaestro, RevisorVisual, TutorLocal,
    VeredictoVisual,
};
pub use personaje::{Acabado, CategoriaPieza, EstiloPeinado, Peinado, RecetaPersonaje};
pub use razonador::{Estadisticas, JuezBlender, JuezValidacion, Nivel, Razonador, Resolucion};

/// FNV-1a de 64 bits para sellos reproducibles, sin depender de Hash ni del ABI.
/// Los campos variables llevan longitud explícita y los enteros son little-endian.
struct Huella(u64);

impl Huella {
    fn nueva() -> Self {
        Self(0xcbf29ce484222325_u64)
    }

    fn bytes(&mut self, datos: &[u8]) {
        for &b in datos {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }

    fn campo(&mut self, datos: &[u8]) {
        self.bytes(&(datos.len() as u64).to_le_bytes());
        self.bytes(datos);
    }
}

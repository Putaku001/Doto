use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

#[derive(Debug, Default)]
pub struct Malla {
    pub vertices: Vec<[f32; 3]>,
    caras: Vec<usize>, // Índices desde 1, separados por un cero al final de cada cara.
}

/// Ejes del plano horizontal de un OBJ con Y hacia arriba.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Eje {
    X,
    Z,
}

impl Eje {
    pub fn indice(self) -> usize {
        match self {
            Self::X => 0,
            Self::Z => 2,
        }
    }

    pub fn profundidad(self) -> Self {
        match self {
            Self::X => Self::Z,
            Self::Z => Self::X,
        }
    }

    /// Componente en coordenadas de Blender tras convertir de Y vertical a Z vertical.
    pub fn blender(self) -> char {
        match self {
            Self::X => 'x',
            Self::Z => 'y',
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anatomia {
    pub vertices: usize,
    pub eje_ancho: Eje,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub proporcion: f32,
    pub perfil: [f32; 8],
    pub simetrica: bool,
}

fn invalido(mensaje: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, mensaje.into())
}

impl Malla {
    pub fn tiene_caras(&self) -> bool {
        !self.caras.is_empty()
    }

    pub fn leer(ruta: impl AsRef<Path>) -> io::Result<Self> {
        Self::parsear(BufReader::new(File::open(ruta)?))
    }

    /// Exporta geometría OBJ con el orden original de vértices y caras.
    pub fn escribir_obj(&self, ruta: impl AsRef<Path>) -> io::Result<()> {
        if self.vertices.is_empty() || self.vertices.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalido("No se puede exportar una malla vacía o no finita"));
        }
        if self.caras.iter().any(|&i| i > self.vertices.len()) {
            return Err(invalido("Una cara referencia un vértice inexistente"));
        }
        let mut salida = BufWriter::with_capacity(64 * 1024, File::create(ruta)?);
        for [x, y, z] in &self.vertices {
            writeln!(salida, "v {x} {y} {z}")?;
        }
        for cara in self.caras.split(|&i| i == 0).filter(|c| !c.is_empty()) {
            salida.write_all(b"f")?;
            for i in cara {
                write!(salida, " {i}")?;
            }
            salida.write_all(b"\n")?;
        }
        salida.flush()
    }

    /// Sin caras se asume correspondencia por índice.
    pub fn misma_topologia(&self, otra: &Malla) -> bool {
        self.vertices.len() == otra.vertices.len() && self.caras == otra.caras
    }

    /// Huella FNV-1a reproducible. Los índices se codifican como u64 little endian.
    pub fn firma_base(&self) -> u64 {
        let mut firma = 0xcbf29ce484222325_u64;
        let mut incorporar = |bytes: &[u8]| {
            for &byte in bytes {
                firma = (firma ^ u64::from(byte)).wrapping_mul(0x100000001b3);
            }
        };
        incorporar(&(self.vertices.len() as u64).to_le_bytes());
        for coordenada in self.vertices.iter().flatten() {
            incorporar(&coordenada.to_le_bytes());
        }
        for &indice in &self.caras {
            incorporar(&(indice as u64).to_le_bytes());
        }
        firma
    }

    /// Búfer de evaluación por hilo. Reutiliza la capacidad y omite la conectividad.
    pub(crate) fn combinar_vertices(
        &mut self,
        base: &Malla,
        deltas: &[(&[[f32; 3]], f32)],
    ) -> io::Result<()> {
        for &(delta, escala) in deltas {
            if delta.len() != base.vertices.len() {
                return Err(invalido("El delta debe tener un vector por vértice"));
            }
            if !escala.is_finite() {
                return Err(invalido("Escala no finita"));
            }
        }
        self.caras.clear();
        self.vertices.clone_from(&base.vertices);
        for &(delta, escala) in deltas {
            for (v, d) in self.vertices.iter_mut().zip(delta) {
                for i in 0..3 {
                    v[i] += escala * d[i];
                }
            }
        }
        if self.vertices.iter().flatten().any(|x| !x.is_finite()) {
            self.vertices.clear();
            return Err(invalido("Vértice no finito al combinar deltas"));
        }
        Ok(())
    }

    /// Valida el OBJ sin almacenar la conectividad, innecesaria para el perfil.
    pub fn analizar_archivo(ruta: impl AsRef<Path>) -> io::Result<Anatomia> {
        let lector = BufReader::with_capacity(64 * 1024, File::open(ruta)?);
        Self::leer_obj(lector, false)?.analizar_anatomia()
    }

    pub fn parsear(lector: impl BufRead) -> io::Result<Self> {
        Self::leer_obj(lector, true)
    }

    fn leer_obj(mut lector: impl BufRead, guardar_caras: bool) -> io::Result<Self> {
        let mut malla = Self::default();
        let mut linea = String::new();
        let mut numero = 0;
        while lector.read_line(&mut linea)? != 0 {
            numero += 1;
            let error = || invalido(format!("OBJ inválido en línea {numero}"));
            let texto = linea
                .trim_start_matches('\u{feff}')
                .split('#')
                .next()
                .unwrap_or("");
            let mut campos = texto.split_ascii_whitespace();
            match campos.next() {
                Some("v") => {
                    let mut v = [0.0_f32; 3];
                    for x in &mut v {
                        *x = campos
                            .next()
                            .ok_or_else(error)?
                            .parse()
                            .map_err(|_| error())?;
                        if !x.is_finite() {
                            return Err(invalido(format!("Vértice no finito en línea {numero}")));
                        }
                    }
                    malla.vertices.push(v);
                }
                Some("f") => {
                    let mut cantidad = 0_usize;
                    let n = malla.vertices.len() as i64;
                    for campo in campos {
                        let indice = campo.split('/').next().ok_or_else(error)?;
                        let i: i64 = indice.parse().map_err(|_| error())?;
                        let i = if i < 0 { n + 1 + i } else { i };
                        if !(1..=n).contains(&i) {
                            return Err(error());
                        }
                        cantidad += 1;
                        if guardar_caras {
                            malla.caras.push(i as usize);
                        }
                    }
                    if cantidad < 3 {
                        return Err(error());
                    }
                    if guardar_caras {
                        malla.caras.push(0);
                    }
                }
                _ => {}
            }
            linea.clear();
        }
        if malla.vertices.is_empty() {
            return Err(invalido("OBJ sin vértices"));
        }
        Ok(malla)
    }

    /// Y vertical. La mayor extensión entre X y Z da el ancho (X si empatan).
    /// Secciones de pies a cabeza, sin muestras = 0.
    pub fn analizar_anatomia(&self) -> io::Result<Anatomia> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for i in 0..3 {
                if !v[i].is_finite() {
                    return Err(invalido("Coordenada no finita"));
                }
                min[i] = min[i].min(v[i]);
                max[i] = max[i].max(v[i]);
            }
        }
        let eje_ancho = if max[2] - min[2] > max[0] - min[0] {
            Eje::Z
        } else {
            Eje::X
        };
        let eje = eje_ancho.indice();
        let ancho = max[eje] - min[eje];
        let alto = max[1] - min[1];
        let proporcion = alto / ancho;
        if !proporcion.is_finite() || proporcion <= 0.0 {
            return Err(invalido("Altura o anchura inválida"));
        }
        let mut izquierda = [f32::INFINITY; 8];
        let mut derecha = [f32::NEG_INFINITY; 8];
        for v in &self.vertices {
            let i = (((v[1] - min[1]) / alto * 8.0) as usize).min(7);
            izquierda[i] = izquierda[i].min(v[eje]);
            derecha[i] = derecha[i].max(v[eje]);
        }
        let mut perfil = [0.0; 8];
        let mut simetrica = true;
        for i in 0..8 {
            if izquierda[i] <= derecha[i] {
                perfil[i] = derecha[i] - izquierda[i];
                // El centro de cada sección puede desviarse hasta un 5 % del ancho.
                let diferencia = (izquierda[i] - min[eje]) - (max[eje] - derecha[i]);
                simetrica &= diferencia.abs() <= 0.1 * ancho;
            }
        }
        Ok(Anatomia {
            vertices: self.vertices.len(),
            eje_ancho,
            min,
            max,
            proporcion,
            perfil,
            simetrica,
        })
    }
}

/// Compara caras en orden. Sin caras se asume correspondencia por índice.
pub fn calcular_delta(base: &Malla, objetivo: &Malla) -> io::Result<Vec<[f32; 3]>> {
    if !base.misma_topologia(objetivo) {
        return Err(invalido("Topologías distintas"));
    }
    let mut delta = Vec::with_capacity(base.vertices.len());
    for (a, b) in base.vertices.iter().zip(&objetivo.vertices) {
        let d = std::array::from_fn(|i| b[i] - a[i]);
        if !d.iter().all(|x| x.is_finite()) {
            return Err(invalido("Delta no finito"));
        }
        delta.push(d);
    }
    Ok(delta)
}

/// Aplica por índice base + escala * delta sin modificar la malla de origen.
pub fn aplicar_delta(base: &Malla, delta: &[[f32; 3]], escala: f32) -> io::Result<Malla> {
    aplicar_deltas(base, &[(delta, escala)])
}

/// Suma los desplazamientos ponderados en el orden indicado y conserva las caras.
pub fn aplicar_deltas(base: &Malla, deltas: &[(&[[f32; 3]], f32)]) -> io::Result<Malla> {
    let mut salida = Malla::default();
    salida.combinar_vertices(base, deltas)?;
    salida.caras.clone_from(&base.caras);
    Ok(salida)
}

/// Afinidad 0–1 con siluetas de referencia, independiente de las unidades del OBJ.
/// Cada fila describe anchos relativos al alto, de pies a cabeza. Son referencias
/// heurísticas con brazos bajos, en A, abiertos y en T, respectivamente.
pub fn evaluar_canon_realista(anatomia: &Anatomia) -> f32 {
    const PERFILES: [[f32; 8]; 4] = [
        [0.15, 0.16, 0.17, 0.22, 0.23, 0.27, 0.28, 0.10],
        [0.20, 0.20, 0.20, 0.52, 0.45, 0.39, 0.31, 0.10],
        [0.17, 0.29, 0.29, 0.26, 0.40, 0.60, 0.74, 0.13],
        [0.17, 0.18, 0.18, 0.20, 0.21, 0.26, 0.99, 0.10],
    ];
    let dimension = |i: usize| anatomia.max[i] - anatomia.min[i];
    let valida = |v: f32| v.is_finite() && v > 0.0;
    if anatomia.vertices == 0
        || !(0..3).map(dimension).all(valida)
        || !valida(anatomia.proporcion)
        || !anatomia.perfil.into_iter().all(valida)
    {
        return 0.0;
    }
    let alto = dimension(1);
    let profundidad = dimension(anatomia.eje_ancho.profundidad().indice()) / alto;
    let perfil = anatomia.perfil.map(|ancho| ancho / alto);
    if !perfil.into_iter().all(valida) {
        return 0.0;
    }
    // El logaritmo penaliza por igual duplicar una medida y reducirla a la mitad.
    // Además del error por octavo, se compara el cambio entre octavos vecinos.
    let mut mejor = f32::INFINITY;
    for referencia in PERFILES {
        let ancho = referencia.into_iter().fold(0.0, f32::max);
        let mut error = 1.5 * (anatomia.proporcion * ancho).ln().powi(2);
        let mut anterior = 0.0;
        for i in 0..8 {
            let desvio = (perfil[i] / referencia[i]).ln();
            error += 0.5 * desvio.powi(2);
            if i > 0 {
                error += 0.125 * (desvio - anterior).powi(2);
            }
            anterior = desvio;
        }
        mejor = mejor.min(error);
    }
    let simetria = if anatomia.simetrica { 1.0 } else { 0.75 };
    simetria * (-mejor - 0.18 * (profundidad / 0.16).ln().powi(2)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canon_y_simetria_al_rotar() {
        let mut m = Malla::default();
        for i in 1..=8 {
            let x = i as f32;
            let y = if i == 8 { 8.0 } else { x - 1.0 };
            m.vertices.extend([[-x, y, -1.0], [x, y, 1.0]]);
        }
        let a = m.analizar_anatomia().unwrap();
        assert_eq!(a.vertices, 16);
        assert_eq!(a.eje_ancho, Eje::X);
        assert_eq!(a.eje_ancho.profundidad(), Eje::Z);
        assert_eq!(a.eje_ancho.blender(), 'x');
        assert_eq!(a.min, [-8.0, 0.0, -1.0]);
        assert_eq!(a.max, [8.0, 8.0, 1.0]);
        assert_eq!(a.proporcion, 0.5);
        assert_eq!(a.perfil, [2., 4., 6., 8., 10., 12., 14., 16.]);
        assert!(a.simetrica);
        for p in &mut m.vertices {
            *p = [p[2] + 7.0, p[1], -p[0] + 11.0];
        }
        let rotada = m.analizar_anatomia().unwrap();
        assert_eq!(rotada.eje_ancho, Eje::Z);
        assert_eq!(rotada.eje_ancho.profundidad(), Eje::X);
        assert_eq!(rotada.eje_ancho.blender(), 'y');
        assert_eq!(rotada.perfil, a.perfil);
        assert_eq!(rotada.proporcion, a.proporcion);
        assert!(rotada.simetrica);
        m.vertices[1][2] += 2.0;
        assert!(!m.analizar_anatomia().unwrap().simetrica);
    }

    #[test]
    fn empate_y_secciones_vacias() {
        let obj = "v 3 0 -1\nv 5 0 1\nv 4 4 0\nf 1 2 3";
        let m = Malla::leer_obj(obj.as_bytes(), false).unwrap();
        assert!(m.caras.is_empty());
        let a = m.analizar_anatomia().unwrap();
        assert_eq!(a.eje_ancho, Eje::X);
        assert_eq!(a.perfil, [2., 0., 0., 0., 0., 0., 0., 0.]);
        let completa = Malla::parsear(obj.as_bytes()).unwrap();
        assert_eq!(a, completa.analizar_anatomia().unwrap());
    }

    #[test]
    fn obj_y_topologia() {
        let leer = |cara| {
            let obj = format!("v 0 0 0\n v 1 0 0 # x\nv 0 1 0\nf {cara}");
            Malla::parsear(obj.as_bytes()).unwrap()
        };
        let base = leer("1 2 3");
        let mut otra = leer("-3//1 -2/1/1 -1");
        assert_eq!(base.firma_base(), 0xce6d21fc8879fa86);
        assert_eq!(base.firma_base(), otra.firma_base());
        assert_ne!(base.firma_base(), leer("1 3 2").firma_base());
        otra.vertices[0][2] = 2.0;
        assert_ne!(base.firma_base(), otra.firma_base());
        assert!(base.misma_topologia(&otra));
        let delta = calcular_delta(&base, &otra).unwrap();
        assert_eq!(delta[0], [0., 0., 2.]);
        let mitad = aplicar_delta(&base, &delta, 0.5).unwrap();
        assert_eq!(mitad.vertices[0], [0., 0., 1.]);
        let finalizada = aplicar_delta(&mitad, &delta, 0.5).unwrap();
        assert_eq!(finalizada.vertices, otra.vertices);
        assert_eq!(finalizada.caras, otra.caras);
        assert_eq!(base.vertices[0], [0.; 3]);
        assert!(calcular_delta(&base, &leer("1 3 2")).is_err());
    }

    #[test]
    fn mezcla_ponderada_y_reuso_de_vertices() {
        let base = Malla::parsear(&b"v 1 0 0\nv 2 0 0\nv 3 0 0\nf 1 2 3"[..]).unwrap();
        let a = [[1., 2., 0.]; 3];
        let b = [[0., 1., 1.]; 3];
        let mezcla: &[(&[[f32; 3]], f32)] = &[(&a, 0.5), (&b, -2.0)];
        let resultado = aplicar_deltas(&base, mezcla).unwrap();
        assert!(resultado.misma_topologia(&base));
        assert_eq!(resultado.vertices[0], [1.5, -1., -2.]);
        assert_eq!(
            aplicar_deltas(&base, &[]).unwrap().firma_base(),
            base.firma_base()
        );
        assert!(aplicar_deltas(&base, &[(&a, 1.), (&b[..2], 1.)]).is_err());
        let mut buffer = Malla::default();
        buffer.combinar_vertices(&base, mezcla).unwrap();
        assert!(buffer.caras.is_empty());
        assert_eq!(buffer.vertices, resultado.vertices);
        let ubicacion = buffer.vertices.as_ptr();
        buffer.combinar_vertices(&base, &[]).unwrap();
        assert_eq!(buffer.vertices.as_ptr(), ubicacion);
        assert_eq!(buffer.vertices, base.vertices);
    }

    #[test]
    fn exportar_obj_preserva_vertices_y_caras() {
        let obj = "v 1.234567 0 0\nv -2 0 0\nv 0 2 0\nv 0 0 1\nf 1 2 3 4\nf -1 -2 -3";
        let mut m = Malla::parsear(obj.as_bytes()).unwrap();
        let ruta = std::env::temp_dir().join(format!("doto-malla-{}.obj", std::process::id()));
        File::create_new(&ruta).unwrap();
        m.escribir_obj(&ruta).unwrap();
        let copia = Malla::leer(&ruta).unwrap();
        assert_eq!(m.firma_base(), copia.firma_base());
        m.vertices[0][1] = f32::NAN;
        assert!(m.escribir_obj(&ruta).is_err());
        assert_eq!(Malla::leer(&ruta).unwrap().vertices, copia.vertices);
        std::fs::remove_file(ruta).unwrap();
    }

    #[test]
    fn canon_continuo_distingue_poses_y_colapso() {
        let mut a = Anatomia {
            vertices: 32,
            eje_ancho: Eje::X,
            min: [-0.5, 0., -0.08],
            max: [0.5, 1., 0.08],
            proporcion: 1.,
            perfil: [0.16, 0.17, 0.19, 0.21, 0.22, 0.25, 1., 0.10],
            simetrica: true,
        };
        let pose_t = evaluar_canon_realista(&a);
        assert!((0.9..=1.).contains(&pose_t));
        a.perfil[0] -= 0.0001;
        assert!(evaluar_canon_realista(&a) < pose_t);
        a.simetrica = false;
        assert!(evaluar_canon_realista(&a) <= 0.75);
        a.simetrica = true;
        a.perfil.swap(0, 6);
        assert!(evaluar_canon_realista(&a) < 0.1);
        a.perfil.swap(0, 6);
        for v in [
            0.,
            -1.,
            f32::INFINITY,
            f32::NAN,
            f32::MAX,
            f32::MIN_POSITIVE,
        ] {
            a.perfil[5] = v;
            assert_eq!(evaluar_canon_realista(&a), 0.);
        }
        a.perfil[5] = 0.25;
        a.proporcion = f32::NAN;
        assert_eq!(evaluar_canon_realista(&a), 0.);
    }

    #[test]
    fn rechaza_delta_invalido() {
        let mut base = Malla::parsear(&b"v 0 1 2"[..]).unwrap();
        assert!(aplicar_delta(&base, &[], 1.).is_err());
        assert!(aplicar_delta(&base, &[[0.; 3]], f32::NAN).is_err());
        assert!(aplicar_delta(&base, &[[f32::INFINITY; 3]], 0.).is_err());
        assert!(aplicar_delta(&base, &[[f32::MAX; 3]], 2.).is_err());
        base.vertices[0][0] = f32::NAN;
        assert!(aplicar_delta(&base, &[[0.; 3]], 1.).is_err());
        assert!(calcular_delta(&base, &base).is_err());
    }

    #[test]
    fn rechaza_datos_invalidos() {
        for obj in ["vn 1 2 3", "v 0 1", "v NaN 0 0", "v 0 1 2\nf 1 2 3"] {
            assert!(Malla::parsear(obj.as_bytes()).is_err());
            assert!(Malla::leer_obj(obj.as_bytes(), false).is_err());
        }
        let plana = Malla::parsear(&b"v 0 0 0\nv 1 0 0"[..]).unwrap();
        assert!(plana.analizar_anatomia().is_err());
    }
}

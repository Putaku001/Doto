use crate::hdc::HiperVector;
use crate::malla::{Anatomia, Eje};
use crate::personaje::{nombre_pieza_valido, CategoriaPieza};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Error, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::atomic::{AtomicU64, Ordering};

/// Los .delta contienen únicamente ternas XYZ en f32 little endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenciaDelta {
    pub base: u64,
    pub vertices: usize,
    pub huella: u64,
}

fn delta_invalido() -> Error {
    Error::new(ErrorKind::InvalidData, "Delta dañado o incompatible")
}

impl ReferenciaDelta {
    // FNV-1a detecta cambios accidentales en la base, la longitud o los desplazamientos.
    fn calcular(base: u64, delta: &[[f32; 3]]) -> io::Result<Self> {
        if delta.is_empty() || delta.iter().flatten().any(|v| !v.is_finite()) {
            return Err(delta_invalido());
        }
        let vertices = delta.len();
        let bytes = base
            .to_le_bytes()
            .into_iter()
            .chain((vertices as u64).to_le_bytes())
            .chain(delta.iter().flatten().flat_map(|x| x.to_le_bytes()));
        let huella = bytes.fold(0xcbf29ce484222325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
        });
        Ok(Self {
            base,
            vertices,
            huella,
        })
    }

    fn longitud(self) -> io::Result<u64> {
        self.vertices
            .checked_mul(12)
            .filter(|&n| n > 0 && n <= isize::MAX as usize)
            .map(|n| n as u64)
            .ok_or_else(delta_invalido)
    }

    /// La memoria solo contiene números, nunca una ruta de archivo externa.
    fn ruta(self, archivo_memoria: &Path, crear: bool) -> io::Result<PathBuf> {
        let carpeta = archivo_memoria.with_file_name("deltas");
        if crear {
            fs::create_dir_all(&carpeta)?;
        }
        if !fs::symlink_metadata(&carpeta)?.is_dir() {
            return Err(delta_invalido());
        }
        Ok(carpeta.join(format!("{:016x}.delta", self.huella)))
    }

    pub fn guardar(archivo_memoria: &Path, base: u64, delta: &[[f32; 3]]) -> io::Result<Self> {
        let referencia = Self::calcular(base, delta)?;
        let ruta = referencia.ruta(archivo_memoria, true)?;
        if !ruta.try_exists()? {
            let resultado = atomico(&ruta, false, |f| {
                for x in delta.iter().flatten() {
                    f.write_all(&x.to_le_bytes())?;
                }
                Ok(())
            });
            match resultado {
                Ok(()) => return Ok(referencia),
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {}
                Err(e) => return Err(e),
            }
        }
        // Verificar también si otro escritor acaba de publicar la misma huella.
        if referencia.cargar(archivo_memoria)? != delta {
            return Err(delta_invalido());
        }
        Ok(referencia)
    }

    pub fn cargar(&self, archivo_memoria: &Path) -> io::Result<Vec<[f32; 3]>> {
        let longitud = self.longitud()?;
        let ruta = self.ruta(archivo_memoria, false)?;
        if !fs::symlink_metadata(&ruta)?.is_file() {
            return Err(delta_invalido());
        }
        let archivo = File::open(ruta)?;
        if archivo.metadata()?.len() != longitud {
            return Err(delta_invalido());
        }
        let mut f = BufReader::new(archivo);
        let mut delta = Vec::new();
        delta
            .try_reserve_exact(self.vertices)
            .map_err(Error::other)?;
        for _ in 0..self.vertices {
            let mut v = [0.0; 3];
            for x in &mut v {
                let mut bytes = [0; 4];
                f.read_exact(&mut bytes)?;
                *x = f32::from_le_bytes(bytes);
            }
            delta.push(v);
        }
        if f.read(&mut [0])? != 0 || Self::calcular(self.base, &delta)? != *self {
            return Err(delta_invalido());
        }
        Ok(delta)
    }
}

// Para volúmenes sin enlaces duros, serializar la comprobación y el cambio
// de nombre. La reserva impide que otros procesos Doto publiquen a la vez.
fn publicar_sin_enlace(temporal: &Path, ruta: &Path) -> io::Result<()> {
    static PUBLICACION: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _turno = PUBLICACION.lock().unwrap_or_else(|e| e.into_inner());
    let mut reserva = ruta.as_os_str().to_owned();
    reserva.push(".lock");
    let bloqueo = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&reserva)
        .map_err(|e| {
            if e.kind() == ErrorKind::AlreadyExists {
                Error::new(ErrorKind::WouldBlock, "Publicación de archivo en curso")
            } else {
                e
            }
        })?;
    let resultado = match fs::symlink_metadata(ruta) {
        Ok(_) => Err(ErrorKind::AlreadyExists.into()),
        Err(e) if e.kind() == ErrorKind::NotFound => fs::rename(temporal, ruta),
        Err(e) => Err(e),
    };
    drop(bloqueo);
    let _ = fs::remove_file(reserva);
    resultado
}

/// Solo elimina el temporal que esta llamada creó con acceso exclusivo.
pub(crate) fn atomico(
    ruta: &Path,
    reemplazar: bool,
    escribir: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    static SIGUIENTE: AtomicU64 = AtomicU64::new(0);
    let (temporal, archivo) = loop {
        let serie = SIGUIENTE.fetch_add(1, Ordering::Relaxed);
        let mut temporal = ruta.as_os_str().to_owned();
        temporal.push(format!(".tmp-{}-{serie}", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporal)
        {
            Ok(f) => break (temporal, f),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    };
    let resultado = (|| {
        let mut f = BufWriter::new(archivo);
        escribir(&mut f)?;
        f.flush()?;
        f.get_ref().sync_all()?;
        drop(f);
        if reemplazar {
            fs::rename(&temporal, ruta)
        } else {
            match fs::hard_link(&temporal, ruta) {
                Ok(()) => {
                    let _ = fs::remove_file(&temporal);
                    Ok(())
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => Err(e),
                Err(_) => publicar_sin_enlace(Path::new(&temporal), ruta),
            }
        }
    })();
    if resultado.is_err() {
        let _ = fs::remove_file(temporal);
    }
    resultado
}

#[derive(Clone, Debug, PartialEq)]
pub enum Contenido {
    ScriptBpy(String),
    Receta {
        objetivo: String,
        orden: String,
    },
    PerfilAnatomico(Anatomia),
    DeltaMalla(ReferenciaDelta),
    Expresion(ReferenciaDelta),
    PiezaModular {
        categoria: CategoriaPieza,
        /// Nombre de archivo dentro de la carpeta piezas/ junto a doto.mem.
        ruta_relativa: String,
        firma_archivo: u64,
    },
}

// En disco, una receta es un bloque B de una sola línea comentada. El lector
// DOTO4 anterior puede conservarlo sin ejecutar la orden como código Python.
const RECETA_V1: &str = "# doto.receta.v1 ";

fn leer_bloque(cuerpo: &str) -> Contenido {
    let receta = cuerpo
        .strip_prefix(RECETA_V1)
        .filter(|s| !s.contains(['\r', '\n']))
        .and_then(|json| serde_json::from_str::<(String, String)>(json).ok())
        .filter(|(objetivo, orden)| !objetivo.trim().is_empty() && !orden.trim().is_empty());
    match receta {
        Some((objetivo, orden)) => Contenido::Receta { objetivo, orden },
        // Un comentario manual antiguo que se parezca al prefijo sigue siendo válido.
        None => Contenido::ScriptBpy(cuerpo.to_owned()),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Recuerdo {
    pub id: u32,
    pub etiquetas: Vec<String>,
    pub concepto: HiperVector,
    pub contenido: Contenido,
    pub exitos: u32,
    pub fallos: u32,
    pub exitos_auto: u32,
    pub fallos_auto: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sinergia {
    /// Identificadores únicos de la combinación completa, en orden creciente.
    pub ids: Vec<u32>,
    pub exitos: u32,
    pub fallos: u32,
    pub exitos_auto: u32,
    pub fallos_auto: u32,
}

fn laplace(exitos: u32, fallos: u32) -> f32 {
    (exitos as f32 + 1.0) / (exitos as f32 + fallos as f32 + 2.0)
}

// Los resultados automáticos equivalen en conjunto a menos de 0.75 votos humanos.
fn ponderar(exitos: u32, fallos: u32, exitos_auto: u32, fallos_auto: u32) -> f32 {
    let n = exitos_auto as f32 + fallos_auto as f32;
    let factor = 0.75 / (n + 2.0);
    (1.0 + exitos as f32 + factor * exitos_auto as f32)
        / (2.0 + exitos as f32 + fallos as f32 + factor * n)
}

impl Recuerdo {
    pub fn confianza(&self) -> f32 {
        laplace(self.exitos, self.fallos)
    }

    pub fn peso(&self) -> f32 {
        ponderar(self.exitos, self.fallos, self.exitos_auto, self.fallos_auto)
    }
}

impl Sinergia {
    pub fn confianza(&self) -> f32 {
        laplace(self.exitos, self.fallos)
    }

    pub fn peso(&self) -> f32 {
        ponderar(self.exitos, self.fallos, self.exitos_auto, self.fallos_auto)
    }
}

#[derive(Clone, Debug)]
pub struct Memoria {
    recuerdos: Vec<Recuerdo>,
    claves: Vec<Vec<HiperVector>>,
    sinergias: Vec<Sinergia>,
    indice: HashMap<Vec<u32>, usize>,
    lotes: BTreeSet<u64>,
    intensidades: BTreeMap<(u32, u8), (u32, u32)>,
    umbral: f32,
}

impl Default for Memoria {
    fn default() -> Self {
        Self {
            recuerdos: Vec::new(),
            claves: Vec::new(),
            sinergias: Vec::new(),
            indice: HashMap::new(),
            lotes: BTreeSet::new(),
            intensidades: BTreeMap::new(),
            umbral: 0.68,
        }
    }
}

pub(crate) fn normalizar(texto: &str) -> Vec<String> {
    let mut etiquetas = Vec::new();
    for e in texto.split(',').map(|s| s.trim().to_lowercase()) {
        if !e.is_empty() && !etiquetas.contains(&e) {
            etiquetas.push(e);
        }
    }
    etiquetas
}

fn claves(etiquetas: &[String]) -> Vec<HiperVector> {
    etiquetas
        .iter()
        .map(|s| HiperVector::de_etiqueta(s))
        .collect()
}

fn similitud(a: &HiperVector, b: &HiperVector) -> f32 {
    1.0 - a.distancia(b) as f32 / 1024.0
}

fn entrada(mensaje: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, mensaje)
}

fn corrupta() -> Error {
    Error::new(ErrorKind::InvalidData, "Memoria dañada o incompatible")
}

fn perfil_valido(a: &Anatomia) -> bool {
    let eje = a.eje_ancho.indice();
    let ancho = a.max[eje] - a.min[eje];
    let alto = a.max[1] - a.min[1];
    a.vertices >= 2
        && (0..3).all(|i| a.min[i] <= a.max[i] && (a.max[i] - a.min[i]).is_finite())
        && ancho > 0.0
        && alto > 0.0
        && a.proporcion.is_finite()
        && a.proporcion > 0.0
        && (a.proporcion - alto / ancho).abs() <= 1e-5 * a.proporcion
        && a.perfil.iter().all(|x| (0.0..=ancho).contains(x))
}

fn votar(exitos: &mut u32, fallos: &mut u32, exito: bool) {
    let n = if exito { exitos } else { fallos };
    *n = n.saturating_add(1);
}

fn conjunto(mut ids: Vec<u32>) -> Vec<u32> {
    ids.sort_unstable();
    ids.dedup();
    ids
}

/// Ocho rangos uniformes de 0.15 a 1.0. Las intensidades menores entran en el primero.
fn rango(peso: f32) -> Option<u8> {
    (0.0..=1.0)
        .contains(&peso)
        .then(|| (((peso - 0.15) * (8.0 / 0.85)) as u8).min(7))
}

type Candidato = (u32, f32);

impl Memoria {
    pub fn recuerdos(&self) -> &[Recuerdo] {
        &self.recuerdos
    }

    pub fn sinergias(&self) -> &[Sinergia] {
        &self.sinergias
    }

    pub fn piezas(&self, categoria: CategoriaPieza) -> Vec<&Recuerdo> {
        self.recuerdos.iter().filter(|r| {
            matches!(r.contenido, Contenido::PiezaModular { categoria: c, .. } if c == categoria)
        }).collect()
    }

    /// Prioriza la cantidad de coincidencias literales. Entre candidatas de
    /// igual cobertura combina la similitud de las etiquetas y la confianza.
    pub fn buscar_pieza(&self, categoria: CategoriaPieza, etiquetas: &str) -> Option<&Recuerdo> {
        let etiquetas = normalizar(etiquetas);
        if etiquetas.is_empty() {
            return None;
        }
        let consulta = claves(&etiquetas);
        let concepto = HiperVector::bundle(&consulta);
        self.piezas(categoria)
            .into_iter()
            .filter_map(|r| {
                let vectores = &self.claves[r.id as usize - 1];
                let mut exactas = 0;
                let mut cobertura = 0;
                let mut suma = 0.0;
                for (etiqueta, clave) in etiquetas.iter().zip(&consulta) {
                    if r.etiquetas.contains(etiqueta) {
                        exactas += 1;
                        cobertura += 1;
                        suma += 1.0;
                    } else {
                        let s = vectores
                            .iter()
                            .map(|v| similitud(clave, v))
                            .fold(0.0, f32::max);
                        if s >= self.umbral {
                            cobertura += 1;
                            suma += s;
                        }
                    }
                }
                if cobertura == 0 {
                    return None;
                }
                let puntos = 0.6 * (suma / etiquetas.len() as f32)
                    + 0.1 * similitud(&concepto, &r.concepto)
                    + 0.3 * r.peso();
                Some((exactas, cobertura, puntos, r))
            })
            .max_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(a.1.cmp(&b.1))
                    .then(a.2.total_cmp(&b.2))
                    .then(b.3.id.cmp(&a.3.id))
            })
            .map(|(_, _, _, r)| r)
    }

    /// El motor corporal solo recibe deltas de cuerpo de la base indicada.
    pub fn deltas(&self, base: u64) -> Vec<(u32, ReferenciaDelta)> {
        self.recuerdos
            .iter()
            .filter_map(|r| match r.contenido {
                Contenido::DeltaMalla(d) if d.base == base => Some((r.id, d)),
                _ => None,
            })
            .collect()
    }

    pub(crate) fn recuerdo(&self, id: u32) -> Option<&Recuerdo> {
        self.recuerdos.get(id.checked_sub(1)? as usize)
    }

    fn delta(&self, id: u32) -> Option<ReferenciaDelta> {
        match self.recuerdo(id)?.contenido {
            Contenido::DeltaMalla(d) => Some(d),
            _ => None,
        }
    }

    pub fn peso_delta(&self, id: u32) -> f32 {
        self.recuerdo(id).map_or(0.5, Recuerdo::peso)
    }

    pub fn peso_combinacion(&self, ids: &[u32]) -> f32 {
        let ordenados;
        let clave = if ids.windows(2).all(|p| p[0] < p[1]) {
            ids
        } else {
            ordenados = conjunto(ids.to_vec());
            &ordenados
        };
        self.indice
            .get(clave)
            .map_or(0.5, |&i| self.sinergias[i].peso())
    }

    pub fn combinaciones_deltas(&self, base: u64) -> Vec<(&Sinergia, f32)> {
        let mut grupos: Vec<_> = self
            .sinergias
            .iter()
            .filter(|s| {
                s.ids
                    .iter()
                    .all(|&id| self.delta(id).is_some_and(|d| d.base == base))
            })
            .map(|s| (s, s.peso()))
            .collect();
        grupos.sort_by(|a, b| b.1.total_cmp(&a.1));
        grupos
    }

    pub fn peso_intensidad(&self, id: u32, peso: f32) -> f32 {
        rango(peso)
            .and_then(|i| self.intensidades.get(&(id, i)))
            .map_or(0.5, |&(e, f)| laplace(e, f))
    }

    pub fn lote_curado(&self, id: u64) -> bool {
        self.lotes.contains(&id)
    }

    pub(crate) fn marcar_curado(&mut self, id: u64) -> io::Result<()> {
        if !self.lotes.insert(id) {
            return Err(Error::new(
                ErrorKind::AlreadyExists,
                "El lote ya fue curado",
            ));
        }
        Ok(())
    }

    pub fn umbral(&self) -> f32 {
        self.umbral
    }

    pub fn fijar_umbral(&mut self, similitud_minima: f32) -> io::Result<()> {
        if !(0.0..=1.0).contains(&similitud_minima) {
            return Err(entrada("La similitud mínima debe estar entre 0 y 1"));
        }
        self.umbral = similitud_minima;
        Ok(())
    }

    pub fn aprender(&mut self, etiquetas: &str, contenido: Contenido) -> io::Result<u32> {
        let etiquetas = normalizar(etiquetas);
        if matches!(
            &contenido,
            Contenido::DeltaMalla(_) | Contenido::Expresion(_) | Contenido::PiezaModular { .. }
        ) {
            // El mismo activo bajo dos nombres cuenta como un solo candidato.
            if let Some((i, r)) = self
                .recuerdos
                .iter_mut()
                .enumerate()
                .find(|(_, r)| r.contenido == contenido)
            {
                if etiquetas.is_empty() || etiquetas.iter().any(|s| s.contains(char::is_control)) {
                    return Err(entrada("Etiquetas vacías o inválidas"));
                }
                for e in etiquetas {
                    if !r.etiquetas.contains(&e) {
                        r.etiquetas.push(e);
                    }
                }
                self.claves[i] = claves(&r.etiquetas);
                r.concepto = HiperVector::bundle(&self.claves[i]);
                return Ok(r.id);
            }
        }
        if let Some(r) = self.recuerdos.iter().find(|r| {
            r.etiquetas.len() == etiquetas.len()
                && etiquetas.iter().all(|e| r.etiquetas.contains(e))
                && r.contenido == contenido
        }) {
            return Ok(r.id);
        }
        self.insertar(etiquetas, contenido, [0; 4])
    }

    fn insertar(
        &mut self,
        etiquetas: Vec<String>,
        contenido: Contenido,
        [exitos, fallos, exitos_auto, fallos_auto]: [u32; 4],
    ) -> io::Result<u32> {
        if etiquetas.is_empty() || etiquetas.iter().any(|s| s.contains(char::is_control)) {
            return Err(entrada("Etiquetas vacías o inválidas"));
        }
        match &contenido {
            Contenido::ScriptBpy(s) if s.trim().is_empty() => return Err(entrada("Script vacío")),
            Contenido::Receta { objetivo, orden }
                if objetivo.trim().is_empty() || orden.trim().is_empty() =>
            {
                return Err(entrada("La receta necesita una orden y un objetivo"));
            }
            Contenido::PerfilAnatomico(a) if !perfil_valido(a) => {
                return Err(entrada("Perfil inválido"))
            }
            Contenido::DeltaMalla(d) | Contenido::Expresion(d) => {
                d.longitud()?;
            }
            Contenido::PiezaModular {
                ruta_relativa,
                firma_archivo,
                ..
            } if !nombre_pieza_valido(ruta_relativa, *firma_archivo) => {
                return Err(entrada("Nombre o firma de pieza inválidos"));
            }
            _ => {}
        }
        let id =
            u32::try_from(self.recuerdos.len() + 1).map_err(|_| Error::other("Memoria llena"))?;
        let vectores = claves(&etiquetas);
        self.recuerdos.push(Recuerdo {
            id,
            etiquetas,
            concepto: HiperVector::bundle(&vectores),
            contenido,
            exitos,
            fallos,
            exitos_auto,
            fallos_auto,
        });
        self.claves.push(vectores);
        Ok(id)
    }

    pub(crate) fn actualizar_script(&mut self, id: u32, codigo: String) -> io::Result<()> {
        if codigo.trim().is_empty() {
            return Err(entrada("Script vacío"));
        }
        let r = self
            .recuerdos
            .iter_mut()
            .find(|r| r.id == id)
            .ok_or_else(|| entrada("ID desconocido"))?;
        match &mut r.contenido {
            Contenido::ScriptBpy(s) => *s = codigo,
            _ => return Err(entrada("El recuerdo no es un script")),
        }
        Ok(())
    }

    fn candidatos(
        &self,
        etiqueta: &str,
        clave: &HiperVector,
        consulta: &HiperVector,
        incluir: &impl Fn(&Contenido) -> bool,
    ) -> Vec<Candidato> {
        let exacta = |r: &Recuerdo| r.etiquetas.iter().any(|e| e == etiqueta);
        let literal = self
            .recuerdos
            .iter()
            .any(|r| incluir(&r.contenido) && exacta(r));
        let mut opciones = Vec::new();
        for (r, vectores) in self.recuerdos.iter().zip(&self.claves) {
            if !incluir(&r.contenido) {
                continue;
            }
            let cercania = if literal {
                if !exacta(r) {
                    continue;
                }
                1.0
            } else {
                let s = vectores
                    .iter()
                    .map(|v| similitud(clave, v))
                    .fold(0.0, f32::max);
                if s < self.umbral {
                    continue;
                }
                s
            };
            let puntos = 0.6 * cercania + 0.1 * similitud(consulta, &r.concepto) + 0.3 * r.peso();
            opciones.push((r.id, puntos));
        }
        opciones.sort_by(|a, b| b.1.total_cmp(&a.1));
        opciones
    }

    fn puntaje(&self, seleccion: &[Candidato]) -> f32 {
        let media = seleccion.iter().map(|x| f64::from(x.1)).sum::<f64>() / seleccion.len() as f64;
        let ids = conjunto(seleccion.iter().map(|x| x.0).collect());
        media as f32 + 0.6 * (self.peso_combinacion(&ids) - 0.5)
    }

    /// Compara la selección individual con combinaciones completas ya evaluadas.
    /// Solo devuelve recuerdos que corresponden a etiquetas de la consulta.
    pub fn buscar(&self, etiquetas: &str) -> Vec<&Recuerdo> {
        self.resolver(etiquetas, |_| true).0
    }

    pub(crate) fn resolver(
        &self,
        etiquetas: &str,
        incluir: impl Fn(&Contenido) -> bool,
    ) -> (Vec<&Recuerdo>, Vec<String>) {
        let etiquetas = normalizar(etiquetas);
        let vectores = claves(&etiquetas);
        let consulta = HiperVector::bundle(&vectores);
        let mut omitidas = Vec::new();
        let mut opciones = Vec::new();
        for (e, v) in etiquetas.into_iter().zip(&vectores) {
            let grupo = self.candidatos(&e, v, &consulta, &incluir);
            if grupo.is_empty() {
                omitidas.push(e);
            } else {
                opciones.push(grupo);
            }
        }
        if opciones.is_empty() {
            return (Vec::new(), omitidas);
        }
        let inicial: Vec<_> = opciones.iter().map(|grupo| grupo[0]).collect();
        let mut mejores = inicial.clone();
        let mut maximo = self.puntaje(&mejores);
        let mut comparar = |propuesta: Vec<Candidato>| {
            let puntos = self.puntaje(&propuesta);
            if puntos > maximo {
                mejores = propuesta;
                maximo = puntos;
            }
        };
        for s in &self.sinergias {
            if s.ids.len() > opciones.len() {
                continue;
            }
            let propuesta: Option<Vec<_>> = opciones
                .iter()
                .map(|grupo| {
                    grupo
                        .iter()
                        .find(|x| s.ids.binary_search(&x.0).is_ok())
                        .copied()
                })
                .collect();
            if let Some(p) = propuesta {
                comparar(p);
            }
        }
        // Una alternativa por posición permite salir de una combinación penalizada.
        for (i, grupo) in opciones.iter().enumerate() {
            if let Some(&segunda) = grupo.get(1) {
                let mut p = inicial.clone();
                p[i] = segunda;
                comparar(p);
            }
        }
        let mut resultado: Vec<&Recuerdo> = Vec::new();
        for (id, _) in mejores {
            if !resultado.iter().any(|r| r.id == id) {
                resultado.push(&self.recuerdos[id as usize - 1]);
            }
        }
        (resultado, omitidas)
    }

    pub fn evaluar(&mut self, ids: &[u32], exito: bool) -> io::Result<()> {
        self.registrar(ids, u32::from(exito), u32::from(!exito), false)
    }

    pub fn evaluar_auto(&mut self, ids: &[u32], exito: bool) -> io::Result<()> {
        self.sumar_auto(ids, usize::from(exito), usize::from(!exito))
    }

    pub(crate) fn sumar_auto(
        &mut self,
        ids: &[u32],
        exitos: usize,
        fallos: usize,
    ) -> io::Result<()> {
        let saturar = |n| u32::try_from(n).unwrap_or(u32::MAX);
        self.registrar(ids, saturar(exitos), saturar(fallos), true)
    }

    pub fn evaluar_mezcla(&mut self, mezcla: &[(u32, f32)], exito: bool) -> io::Result<()> {
        let mut identidad = None;
        let mut rangos = BTreeMap::new();
        for &(id, peso) in mezcla {
            let d = self
                .delta(id)
                .ok_or_else(|| entrada("Se esperaba un delta"))?;
            let i = rango(peso).ok_or_else(|| entrada("Intensidad fuera de 0..1"))?;
            if *identidad.get_or_insert((d.base, d.vertices)) != (d.base, d.vertices)
                || rangos.insert(id, i).is_some()
            {
                return Err(entrada("Deltas repetidos o incompatibles"));
            }
        }
        self.evaluar(&rangos.keys().copied().collect::<Vec<_>>(), exito)?;
        for clave in rangos {
            let (e, f) = self.intensidades.entry(clave).or_default();
            votar(e, f, exito);
        }
        Ok(())
    }

    fn registrar(&mut self, ids: &[u32], exitos: u32, fallos: u32, auto: bool) -> io::Result<()> {
        let ids = conjunto(ids.to_vec());
        if ids.is_empty() || ids.iter().any(|&id| self.recuerdo(id).is_none()) {
            return Err(entrada("Se necesitan identificadores válidos"));
        }
        if (exitos, fallos) == (0, 0) {
            return Ok(());
        }
        let sumar = |e: &mut u32, f: &mut u32| {
            *e = e.saturating_add(exitos);
            *f = f.saturating_add(fallos);
        };
        for &id in &ids {
            let r = &mut self.recuerdos[id as usize - 1];
            if auto {
                sumar(&mut r.exitos_auto, &mut r.fallos_auto);
            } else {
                sumar(&mut r.exitos, &mut r.fallos);
            }
        }
        if ids.len() > 1 {
            let i = *self.indice.entry(ids.clone()).or_insert_with(|| {
                self.sinergias.push(Sinergia {
                    ids,
                    exitos: 0,
                    fallos: 0,
                    exitos_auto: 0,
                    fallos_auto: 0,
                });
                self.sinergias.len() - 1
            });
            let s = &mut self.sinergias[i];
            if auto {
                sumar(&mut s.exitos_auto, &mut s.fallos_auto);
            } else {
                sumar(&mut s.exitos, &mut s.fallos);
            }
        }
        Ok(())
    }

    /// DOTO4 usa cabeceras con campos separados por tabulaciones. La longitud
    /// del contenido en bytes permite conservar incluso scripts multilínea.
    fn escribir(&self, mut f: impl Write) -> io::Result<()> {
        writeln!(
            f,
            "DOTO4\n{}\t{}\t{}\t{}\t{}",
            self.umbral,
            self.recuerdos.len(),
            self.sinergias.len(),
            self.lotes.len(),
            self.intensidades.len()
        )?;
        for r in &self.recuerdos {
            let datos;
            let (tipo, texto) = match &r.contenido {
                Contenido::ScriptBpy(codigo) => ("B", codigo),
                Contenido::Receta { objetivo, orden } => {
                    datos = format!("{RECETA_V1}{}", serde_json::to_string(&(objetivo, orden))?);
                    ("B", &datos)
                }
                Contenido::PerfilAnatomico(a) => {
                    let eje = match a.eje_ancho {
                        Eje::X => "X",
                        Eje::Z => "Z",
                    };
                    let valores = a
                        .min
                        .iter()
                        .chain(&a.max)
                        .chain(&a.perfil)
                        .map(f32::to_string)
                        .collect::<Vec<_>>()
                        .join(" ");
                    datos = format!(
                        "{} {eje} {} {} {valores}",
                        a.vertices, a.simetrica, a.proporcion
                    );
                    ("P", &datos)
                }
                Contenido::DeltaMalla(d) | Contenido::Expresion(d) => {
                    datos = format!("{} {} {}", d.base, d.vertices, d.huella);
                    let tipo = if matches!(r.contenido, Contenido::Expresion(_)) {
                        "E"
                    } else {
                        "D"
                    };
                    (tipo, &datos)
                }
                Contenido::PiezaModular {
                    categoria,
                    ruta_relativa,
                    firma_archivo,
                } => {
                    datos = format!("{categoria}\t{firma_archivo}\t{ruta_relativa}");
                    ("M", &datos)
                }
            };
            writeln!(
                f,
                "{tipo}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n{texto}",
                r.id,
                r.exitos,
                r.fallos,
                r.exitos_auto,
                r.fallos_auto,
                texto.len(),
                r.etiquetas.join(",")
            )?;
        }
        for s in &self.sinergias {
            let ids = s
                .ids
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            writeln!(
                f,
                "S\t{}\t{}\t{}\t{}\t{ids}",
                s.exitos, s.fallos, s.exitos_auto, s.fallos_auto
            )?;
        }
        for id in &self.lotes {
            writeln!(f, "L\t{id}")?;
        }
        for ((id, i), (e, b)) in &self.intensidades {
            writeln!(f, "I\t{id}\t{i}\t{e}\t{b}")?;
        }
        Ok(())
    }

    pub fn guardar(&self, ruta: impl AsRef<Path>) -> io::Result<()> {
        atomico(ruta.as_ref(), true, |f| self.escribir(f))
    }

    pub fn cargar(ruta: impl AsRef<Path>) -> io::Result<Self> {
        match fs::read_to_string(ruta) {
            Ok(datos) => Self::leer(&datos),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e),
        }
    }

    fn leer(mut datos: &str) -> io::Result<Self> {
        let mut m = Self::default();
        let version = match linea(&mut datos)? {
            "DOTO1" => {
                while !datos.is_empty() {
                    m.leer_recuerdo(&mut datos, 1)?;
                }
                return Ok(m);
            }
            "DOTO2" => 2,
            "DOTO3" => 3,
            "DOTO4" => 4,
            _ => return Err(corrupta()),
        };
        let mut campos = linea(&mut datos)?.split('\t');
        m.fijar_umbral(valor(campos.next())?)
            .map_err(|_| corrupta())?;
        let n = valor::<usize>(campos.next())?;
        let k = valor::<usize>(campos.next())?;
        let lotes = if version >= 3 {
            valor::<usize>(campos.next())?
        } else {
            0
        };
        let rangos = if version >= 3 {
            valor::<usize>(campos.next())?
        } else {
            0
        };
        if campos.next().is_some() {
            return Err(corrupta());
        }
        for _ in 0..n {
            m.leer_recuerdo(&mut datos, version)?;
        }
        for _ in 0..k {
            m.leer_sinergia(linea(&mut datos)?, version >= 3)?;
        }
        for _ in 0..lotes {
            let id = valor(linea(&mut datos)?.strip_prefix("L\t"))?;
            m.marcar_curado(id).map_err(|_| corrupta())?;
        }
        for _ in 0..rangos {
            m.leer_intensidad(linea(&mut datos)?)?;
        }
        if !datos.is_empty() {
            return Err(corrupta());
        }
        Ok(m)
    }

    fn leer_recuerdo(&mut self, datos: &mut &str, version: u8) -> io::Result<()> {
        let mut campos = linea(datos)?.split('\t');
        let tipo = if version == 1 {
            Some("B")
        } else {
            campos.next()
        };
        let id = valor::<u32>(campos.next())?;
        let votos = leer_votos(&mut campos, version >= 3)?;
        let n = valor(campos.next())?;
        let texto = campos.next().ok_or_else(corrupta)?;
        let etiquetas = normalizar(texto);
        if campos.next().is_some() || etiquetas.join(",") != texto {
            return Err(corrupta());
        }
        let (cuerpo, cola) = datos.split_at_checked(n).ok_or_else(corrupta)?;
        *datos = cola.strip_prefix('\n').ok_or_else(corrupta)?;
        let contenido = match tipo {
            Some("B") if version == 4 => leer_bloque(cuerpo),
            Some("B") => Contenido::ScriptBpy(cuerpo.to_owned()),
            Some("P") => Contenido::PerfilAnatomico(leer_perfil(cuerpo)?),
            Some("D" | "E") if version >= 3 => {
                let mut c = cuerpo.split_ascii_whitespace();
                let d = ReferenciaDelta {
                    base: valor(c.next())?,
                    vertices: valor(c.next())?,
                    huella: valor(c.next())?,
                };
                if c.next().is_some() {
                    return Err(corrupta());
                }
                match tipo {
                    Some("D") => Contenido::DeltaMalla(d),
                    Some("E") if version >= 4 => Contenido::Expresion(d),
                    _ => return Err(corrupta()),
                }
            }
            Some("M") if version >= 4 => {
                let mut c = cuerpo.split('\t');
                let categoria = valor(c.next())?;
                let firma_archivo = valor(c.next())?;
                let ruta_relativa = c.next().ok_or_else(corrupta)?.to_owned();
                if c.next().is_some() {
                    return Err(corrupta());
                }
                Contenido::PiezaModular {
                    categoria,
                    ruta_relativa,
                    firma_archivo,
                }
            }
            _ => return Err(corrupta()),
        };
        // Conservar los IDs incluso si una memoria antigua contiene duplicados.
        if self
            .insertar(etiquetas, contenido, votos)
            .map_err(|_| corrupta())?
            != id
        {
            return Err(corrupta());
        }
        Ok(())
    }

    fn leer_sinergia(&mut self, linea: &str, actual: bool) -> io::Result<()> {
        let mut campos = linea.split('\t');
        if campos.next() != Some("S") {
            return Err(corrupta());
        }
        let votos = leer_votos(&mut campos, actual)?;
        let [exitos, fallos, exitos_auto, fallos_auto] = votos;
        let ids: Vec<u32> = campos
            .next()
            .ok_or_else(corrupta)?
            .split(',')
            .map(|s| valor(Some(s)))
            .collect::<io::Result<_>>()?;
        if campos.next().is_some()
            || votos == [0; 4]
            || ids.len() < 2
            || ids.windows(2).any(|p| p[0] >= p[1])
            || self.indice.contains_key(&ids)
        {
            return Err(corrupta());
        }
        for &id in &ids {
            let r = self.recuerdo(id).ok_or_else(corrupta)?;
            if exitos > r.exitos
                || fallos > r.fallos
                || exitos_auto > r.exitos_auto
                || fallos_auto > r.fallos_auto
            {
                return Err(corrupta());
            }
        }
        self.indice.insert(ids.clone(), self.sinergias.len());
        self.sinergias.push(Sinergia {
            ids,
            exitos,
            fallos,
            exitos_auto,
            fallos_auto,
        });
        Ok(())
    }

    fn leer_intensidad(&mut self, linea: &str) -> io::Result<()> {
        let mut c = linea.split('\t');
        if c.next() != Some("I") {
            return Err(corrupta());
        }
        let id = valor(c.next())?;
        let i = valor(c.next())?;
        let e = valor(c.next())?;
        let f = valor(c.next())?;
        if c.next().is_some()
            || i >= 8
            || (e, f) == (0, 0)
            || self.delta(id).is_none()
            || self.intensidades.insert((id, i), (e, f)).is_some()
        {
            return Err(corrupta());
        }
        let mut suma = (0u32, 0u32);
        for (_, &(a, b)) in self.intensidades.range((id, 0)..=(id, 7)) {
            suma.0 = suma.0.saturating_add(a);
            suma.1 = suma.1.saturating_add(b);
        }
        let r = self.recuerdo(id).ok_or_else(corrupta)?;
        if suma.0 > r.exitos || suma.1 > r.fallos {
            return Err(corrupta());
        }
        Ok(())
    }
}

fn leer_votos(campos: &mut std::str::Split<'_, char>, actual: bool) -> io::Result<[u32; 4]> {
    let mut votos = [0; 4];
    for n in votos.iter_mut().take(if actual { 4 } else { 2 }) {
        *n = valor(campos.next())?;
    }
    Ok(votos)
}

fn linea<'a>(datos: &mut &'a str) -> io::Result<&'a str> {
    let (linea, resto) = datos.split_once('\n').ok_or_else(corrupta)?;
    *datos = resto;
    Ok(linea)
}

fn valor<T: FromStr>(campo: Option<&str>) -> io::Result<T> {
    campo.and_then(|s| s.parse().ok()).ok_or_else(corrupta)
}

fn leer_perfil(texto: &str) -> io::Result<Anatomia> {
    let mut c = texto.split_ascii_whitespace();
    let vertices = valor(c.next())?;
    let eje_ancho = match c.next() {
        Some("X") => Eje::X,
        Some("Z") => Eje::Z,
        _ => return Err(corrupta()),
    };
    let simetrica = valor(c.next())?;
    let proporcion = valor(c.next())?;
    let mut min = [0.0; 3];
    let mut max = [0.0; 3];
    let mut perfil = [0.0; 8];
    for x in min.iter_mut().chain(&mut max).chain(&mut perfil) {
        *x = valor(c.next())?;
    }
    if c.next().is_some() {
        return Err(corrupta());
    }
    Ok(Anatomia {
        vertices,
        eje_ancho,
        min,
        max,
        proporcion,
        perfil,
        simetrica,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn script(codigo: &str) -> Contenido {
        Contenido::ScriptBpy(codigo.into())
    }

    fn perfil() -> Anatomia {
        Anatomia {
            vertices: 16,
            eje_ancho: Eje::Z,
            min: [-0.25, 0., -1.],
            max: [0.25, 8., 1.],
            proporcion: 4.,
            perfil: [1., 2., 1.2, 0.3, 1., 1., 1.4, 0.9],
            simetrica: true,
        }
    }

    fn buscar(m: &Memoria, q: &str) -> Vec<u32> {
        m.buscar(q).iter().map(|r| r.id).collect()
    }

    fn pieza(categoria: CategoriaPieza, firma: u64) -> Contenido {
        Contenido::PiezaModular {
            categoria,
            ruta_relativa: format!("{firma:016x}.obj"),
            firma_archivo: firma,
        }
    }

    #[test]
    fn busca_piezas_por_categoria_cobertura_y_confianza() -> io::Result<()> {
        use CategoriaPieza::{Cabello, Ojos, RopaSuperior};
        let mut m = Memoria::default();
        m.aprender("negro", pieza(Cabello, 1))?;
        m.aprender("largo,negro", pieza(Cabello, 2))?;
        m.aprender("largo,negro", pieza(Ojos, 3))?;
        m.aprender("largo,negro", pieza(Cabello, 4))?;
        m.aprender("negro,largo", script("a"))?;
        m.evaluar(&[1, 3, 4], true)?;
        assert_eq!(m.piezas(Cabello).len(), 3);
        assert_eq!(m.buscar_pieza(Cabello, "negro, LARGO").unwrap().id, 4);
        assert_eq!(m.buscar_pieza(Ojos, "negro").unwrap().id, 3);
        assert!(m.buscar_pieza(RopaSuperior, "largo").is_none());
        assert!(m.buscar_pieza(Cabello, "").is_none());
        m.aprender("hombros", pieza(RopaSuperior, 8))?;
        assert_eq!(m.buscar_pieza(RopaSuperior, "hombroz").unwrap().id, 6);
        m.fijar_umbral(1.0)?;
        assert!(m.buscar_pieza(RopaSuperior, "hombroz").is_none());
        Ok(())
    }

    #[test]
    fn doto4_conserva_expresiones_piezas_y_votos_sin_mezclar_motores() -> io::Result<()> {
        let mut m = Memoria::default();
        let d = ReferenciaDelta::calcular(33, &[[0.1; 3]])?;
        m.aprender("alto", Contenido::DeltaMalla(d))?;
        m.aprender("sonrisa", Contenido::Expresion(d))?;
        assert_eq!(m.aprender("alegre", Contenido::Expresion(d))?, 2);
        m.aprender("azul", pieza(CategoriaPieza::Ojos, 9))?;
        m.aprender(
            "rig",
            Contenido::PiezaModular {
                categoria: CategoriaPieza::Esqueleto,
                ruta_relativa: "000000000000000a.glb".into(),
                firma_archivo: 10,
            },
        )?;
        m.evaluar(&[1, 2, 3, 4], true)?;
        m.evaluar_auto(&[2, 3], false)?;
        assert!(m.evaluar_mezcla(&[(2, 0.3)], true).is_err());
        let mut datos = Vec::new();
        m.escribir(&mut datos)?;
        let texto = std::str::from_utf8(&datos).unwrap();
        assert!(texto.starts_with("DOTO4\n"));
        let copia = Memoria::leer(texto)?;
        assert_eq!(copia.recuerdos(), m.recuerdos());
        assert_eq!(copia.sinergias(), m.sinergias());
        assert_eq!(copia.deltas(33), [(1, d)]);
        assert!(copia.combinaciones_deltas(33).is_empty());
        for ruta in [
            "../0000000000009.obj",
            "0000000000000008.obj",
            "0000000000000009.OBJ",
        ] {
            let pieza = Contenido::PiezaModular {
                categoria: CategoriaPieza::Ojos,
                ruta_relativa: ruta.into(),
                firma_archivo: 9,
            };
            assert!(m.aprender("azul", pieza).is_err());
            assert!(Memoria::leer(&texto.replace("0000000000000009.obj", ruta)).is_err());
        }
        assert!(Memoria::leer(&texto.replacen("DOTO4", "DOTO3", 1)).is_err());
        Ok(())
    }

    #[test]
    fn conserva_doto3_con_lote_intensidad_y_ambos_tipos_de_votos() -> io::Result<()> {
        let datos = concat!(
            "DOTO3\n0.72\t2\t1\t1\t1\n",
            "D\t1\t3\t0\t2\t4\t5\talto\n7 1 2\n",
            "D\t2\t2\t1\t3\t4\t5\tfuerte\n7 1 3\n",
            "S\t2\t0\t1\t4\t1,2\nL\t500\nI\t1\t0\t3\t0\n"
        );
        let m = Memoria::leer(datos)?;
        assert_eq!(m.umbral(), 0.72);
        assert!(m.lote_curado(500));
        assert_eq!(m.peso_intensidad(1, 0.2), 0.8);
        assert_eq!(m.sinergias()[0].fallos_auto, 4);
        assert_eq!(m.recuerdos()[1].exitos, 2);
        let mut nuevo = Vec::new();
        m.escribir(&mut nuevo)?;
        assert_eq!(
            String::from_utf8(nuevo).unwrap(),
            datos.replacen("DOTO3", "DOTO4", 1)
        );
        Ok(())
    }

    #[test]
    fn coincidencia_literal_y_aproximada() -> io::Result<()> {
        let mut m = Memoria::default();
        m.aprender("Hombros", script("a"))?;
        assert_eq!(buscar(&m, "shoulder,hombroz"), [1]);
        assert!(m.buscar("cintura").is_empty());
        m.fijar_umbral(1.)?;
        assert!(m.buscar("hombroz").is_empty());
        assert!(m.fijar_umbral(f32::NAN).is_err());
        m.evaluar(&[1], true)?;
        m.aprender("shoulder", script("b"))?;
        assert_eq!(buscar(&m, "shoulder"), [2]);
        Ok(())
    }

    #[test]
    fn normaliza_y_valida_antes_de_votar() -> io::Result<()> {
        let mut m = Memoria::default();
        let id = m.aprender("ALTO, alto, Tórax", script("a"))?;
        assert_eq!(m.aprender("tórax,alto", script("a"))?, id);
        assert!(m.evaluar(&[id, 0], true).is_err());
        assert!(m.evaluar(&[], false).is_err());
        assert_eq!(m.recuerdos()[0].confianza(), 0.5);
        m.evaluar(&[id, id], true)?;
        assert_eq!(m.recuerdos()[0].confianza(), 2.0 / 3.0);
        assert!(m.sinergias().is_empty());
        Ok(())
    }

    #[test]
    fn la_combinacion_probada_supera_al_ganador_individual() -> io::Result<()> {
        let mut m = Memoria::default();
        m.aprender("altura", script("a"))?;
        m.aprender("altura", script("b"))?;
        m.aprender("hombros", script("c"))?;
        for _ in 0..6 {
            m.evaluar(&[1], true)?;
        }
        m.evaluar(&[3, 2], true)?;
        m.evaluar(&[2, 3], true)?;
        assert_eq!(m.sinergias().len(), 1);
        assert_eq!(m.sinergias()[0].ids, [2, 3]);
        assert_eq!(m.sinergias()[0].exitos, 2);
        assert_eq!(buscar(&m, "altura"), [1]);
        assert_eq!(buscar(&m, "hombros,altura,hombros"), [3, 2]);
        assert_eq!(buscar(&m, "altura,hombros"), [2, 3]);
        for _ in 0..3 {
            m.evaluar(&[3, 2], false)?;
        }
        assert_eq!(buscar(&m, "altura,hombros"), [1, 3]);
        Ok(())
    }

    #[test]
    fn conserva_doto1_incluso_con_duplicados() -> io::Result<()> {
        let mut m = Memoria::leer("DOTO1\n1\t9\t1\t3\talto\na\nb\n2\t2\t3\t3\talto\na\nb\n")?;
        m.actualizar_script(1, "c".into())?;
        assert_eq!(m.recuerdos()[0].exitos, 9);
        assert_eq!(m.recuerdos()[1].id, 2);
        assert_eq!(m.recuerdos()[1].fallos, 3);
        assert_eq!(m.recuerdos()[1].contenido, script("a\nb"));
        Ok(())
    }

    #[test]
    fn doto4_persistencia_y_validacion() -> io::Result<()> {
        let ruta = std::env::temp_dir().join(format!("doto2-{}.txt", std::process::id()));
        let mut m = Memoria::default();
        m.fijar_umbral(0.75)?;
        m.aprender("muñeca", script("# á\r\nprint('✓')\nDOTO2\n\t"))?;
        m.aprender("atleta", Contenido::PerfilAnatomico(perfil()))?;
        m.guardar(&ruta)?;
        m.evaluar(&[1, 2], false)?;
        m.guardar(&ruta)?;
        let copia = Memoria::cargar(&ruta)?;
        let datos = fs::read_to_string(&ruta)?;
        fs::remove_file(ruta)?;
        assert_eq!(copia.recuerdos(), m.recuerdos());
        assert_eq!(copia.sinergias(), m.sinergias());
        assert_eq!(copia.umbral(), 0.75);
        assert_eq!(buscar(&copia, "atleta,muñeca"), [2, 1]);
        assert!(Memoria::leer(datos.trim_end()).is_err());
        assert!(Memoria::leer(&datos.replace("1,2", "1,9")).is_err());
        assert!(Memoria::leer(&datos.replace("1.2", "NaN")).is_err());
        assert!(Memoria::leer("DOTO1\n1\t0\t0\t999\taltura\na\n").is_err());
        Ok(())
    }

    #[test]
    fn importa_doto2_con_confianzas_y_orden() -> io::Result<()> {
        let m = Memoria::leer(
            "DOTO2\n0.73\t2\t1\nB\t1\t2\t1\t1\ta\nx\nB\t2\t4\t2\t1\tb\ny\nS\t1\t1\t1,2\n",
        )?;
        assert_eq!(m.umbral(), 0.73);
        assert_eq!(m.recuerdos()[1].exitos, 4);
        assert_eq!(m.recuerdos()[0].exitos_auto, 0);
        assert_eq!(m.sinergias()[0].fallos, 1);
        assert_eq!(m.peso_combinacion(&[2, 1]), 0.5);
        Ok(())
    }

    #[test]
    fn delta_binario_concurrente_y_corrupcion() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("doto-delta-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let ruta = dir.join("doto.mem");
        let datos = [[0.25, -1., 0.], [2., 3., -0.5]];
        assert!(ReferenciaDelta::guardar(&ruta, 1, &[]).is_err());
        assert!(ReferenciaDelta::guardar(&ruta, 1, &[[f32::NAN; 3]]).is_err());
        let guardar = || ReferenciaDelta::guardar(&ruta, 7, &datos);
        let d = std::thread::scope(|s| {
            let otro = s.spawn(guardar);
            let d = guardar()?;
            assert_eq!(otro.join().unwrap()?, d);
            Ok::<_, io::Error>(d)
        })?;
        let archivo = d.ruta(&ruta, false)?;
        assert_eq!(fs::read_dir(dir.join("deltas"))?.count(), 1);
        assert_eq!(d.cargar(&ruta)?, datos);
        let mut bytes = fs::read(&archivo)?;
        assert_eq!(bytes.len(), 24);
        assert_eq!(&bytes[..4], &0.25f32.to_le_bytes());
        bytes[0] ^= 1;
        fs::write(&archivo, &bytes)?;
        assert!(d.cargar(&ruta).is_err());
        assert!(guardar().is_err());
        assert_eq!(fs::read(&archivo)?, bytes);
        bytes[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        fs::write(&archivo, &bytes)?;
        assert!(d.cargar(&ruta).is_err());
        fs::write(&archivo, &bytes[..20])?;
        assert!(d.cargar(&ruta).is_err());
        fs::remove_file(archivo)?;
        fs::remove_dir(dir.join("deltas"))?;
        fs::remove_dir(dir)
    }

    #[test]
    fn publicar_sin_enlaces_conserva_archivos_ajenos() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("doto-publicar-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let ruta = dir.join("prueba.delta");
        let temp = dir.join("origen.tmp");
        fs::write(&temp, "uno")?;
        publicar_sin_enlace(&temp, &ruta)?;
        assert!(!temp.exists());
        fs::write(&temp, "dos")?;
        assert_eq!(
            publicar_sin_enlace(&temp, &ruta).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&ruta)?, b"uno");
        assert_eq!(fs::read(&temp)?, b"dos");
        fs::remove_file(ruta)?;
        fs::remove_file(temp)?;
        fs::remove_dir(dir)
    }

    #[test]
    fn acumula_en_bloque_saturando_sin_modificar_votos_humanos() -> io::Result<()> {
        let mut m = Memoria::default();
        m.aprender("altura", script("a"))?;
        m.aprender("hombros", script("b"))?;
        assert!(m.sumar_auto(&[1, 3], 10, 1).is_err());
        m.sumar_auto(&[1, 2], 0, 0)?;
        assert!(m.sinergias().is_empty());
        m.evaluar(&[1, 2], false)?;
        m.sumar_auto(&[2, 1, 2], 10, 3)?;
        m.evaluar_auto(&[1, 2], true)?;
        assert_eq!(m.recuerdos()[0].exitos_auto, 11);
        assert_eq!(m.sinergias()[0].fallos_auto, 3);
        m.sumar_auto(&[1, 2], usize::MAX, usize::MAX)?;
        assert_eq!(m.sinergias()[0].exitos_auto, u32::MAX);
        assert_eq!(m.recuerdos()[1].fallos_auto, u32::MAX);
        assert_eq!(m.sinergias()[0].fallos, 1);
        assert_eq!(m.recuerdos()[1].exitos, 0);
        Ok(())
    }

    #[test]
    fn votos_por_rango_y_prioridad_humana() -> io::Result<()> {
        let mut m = Memoria::default();
        for (i, base) in [11, 11, 12].into_iter().enumerate() {
            let d = ReferenciaDelta::calcular(base, &[[i as f32; 3]])?;
            m.aprender("brazo", Contenido::DeltaMalla(d))?;
        }
        assert_eq!(m.deltas(11).len(), 2);
        assert!(m.evaluar_mezcla(&[(1, 0.2), (2, f32::NAN)], true).is_err());
        assert!(m.evaluar_mezcla(&[(1, 0.2), (3, 0.3)], true).is_err());
        assert!(m.evaluar_mezcla(&[(1, 0.2), (1, 0.3)], true).is_err());
        assert_eq!(m.recuerdos()[0].exitos, 0);
        assert_eq!(m.peso_combinacion(&[1, 2]), 0.5);
        for _ in 0..2000 {
            m.evaluar_auto(&[1, 2], true)?;
        }
        assert_eq!(m.recuerdos()[0].confianza(), 0.5);
        assert_eq!(m.peso_intensidad(1, 0.2), 0.5);
        assert!(m.peso_delta(1) > 0.5);
        assert!(m.peso_combinacion(&[2, 1]) > 0.5);
        m.evaluar_mezcla(&[(2, 1.), (1, 0.2)], false)?;
        assert!(m.peso_combinacion(&[1, 2]) < 0.5);
        assert!(m.peso_delta(2) < 0.5);
        assert_eq!(m.peso_intensidad(2, 0.99), 1. / 3.);
        assert_eq!(m.peso_intensidad(2, 0.2), 0.5);
        assert!(m.combinaciones_deltas(12).is_empty());
        m.marcar_curado(77)?;
        let mut bytes = Vec::new();
        m.escribir(&mut bytes)?;
        let texto = std::str::from_utf8(&bytes).unwrap();
        let mut copia = Memoria::leer(texto)?;
        assert!(copia.lote_curado(77));
        assert!(copia.marcar_curado(77).is_err());
        assert_eq!(copia.sinergias(), m.sinergias());
        assert_eq!(copia.combinaciones_deltas(11), m.combinaciones_deltas(11));
        assert_eq!(copia.peso_intensidad(1, 0.2), 1. / 3.);
        assert_eq!(copia.deltas(11), m.deltas(11));
        assert!(Memoria::leer(&texto.replace("I\t1\t0", "I\t1\t8")).is_err());
        Ok(())
    }
}

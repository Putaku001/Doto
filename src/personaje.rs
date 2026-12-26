//! Recetas de personajes, resolución de etiquetas y almacén local de piezas.
use crate::hdc::HiperVector;
use crate::malla::Malla;
use crate::memoria::{atomico, Contenido, Memoria, Recuerdo, ReferenciaDelta};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::{fmt, fs};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CategoriaPieza {
    CuerpoBase,
    Ojos,
    Cabello,
    RopaSuperior,
    RopaInferior,
    Calzado,
    Accesorio,
    Esqueleto,
    AnatomiaExtra,
}

impl CategoriaPieza {
    pub const TODAS: [Self; 9] = [
        Self::CuerpoBase,
        Self::Ojos,
        Self::Cabello,
        Self::RopaSuperior,
        Self::RopaInferior,
        Self::Calzado,
        Self::Accesorio,
        Self::Esqueleto,
        Self::AnatomiaExtra,
    ];

    pub fn nombre(self) -> &'static str {
        match self {
            Self::CuerpoBase => "cuerpo_base",
            Self::Ojos => "ojos",
            Self::Cabello => "cabello",
            Self::RopaSuperior => "ropa_superior",
            Self::RopaInferior => "ropa_inferior",
            Self::Calzado => "calzado",
            Self::Accesorio => "accesorio",
            Self::Esqueleto => "esqueleto",
            Self::AnatomiaExtra => "anatomia_extra",
        }
    }
}

impl fmt::Display for CategoriaPieza {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.nombre())
    }
}

impl FromStr for CategoriaPieza {
    type Err = io::Error;
    fn from_str(texto: &str) -> io::Result<Self> {
        let clave = texto
            .trim()
            .to_lowercase()
            .replace('í', "i")
            .replace(['-', '_', ' '], "");
        Self::TODAS
            .into_iter()
            .find(|c| c.nombre().replace('_', "") == clave)
            .ok_or_else(|| invalido(format!("Categoría desconocida «{texto}»")))
    }
}

fn invalido(mensaje: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, mensaje.into())
}

fn dato(mensaje: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, mensaje.to_owned())
}

fn recuerdo(memoria: &Memoria, id: u32) -> io::Result<&Recuerdo> {
    id.checked_sub(1)
        .and_then(|i| memoria.recuerdos().get(i as usize))
        .ok_or_else(|| invalido(format!("No existe el recuerdo #{id}")))
}

/// Tratamientos de exportación opcionales. El valor predeterminado conserva
/// el ensamblaje original, sin transferencias ni contornos adicionales.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Acabado {
    pub pesos: bool,
    pub normales: bool,
    pub outline: bool,
}

impl Acabado {
    pub const ANIME: Self = Self {
        pesos: true,
        normales: true,
        outline: true,
    };
}

impl FromStr for Acabado {
    type Err = io::Error;

    fn from_str(texto: &str) -> io::Result<Self> {
        if texto.trim().eq_ignore_ascii_case("anime") {
            return Ok(Self::ANIME);
        }
        let mut acabado = Self::default();
        for opcion in texto.split(',').map(str::trim) {
            let activa = match opcion.to_ascii_lowercase().as_str() {
                "pesos" => &mut acabado.pesos,
                "normales" => &mut acabado.normales,
                "outline" => &mut acabado.outline,
                "anime" => return Err(invalido("Usa anime sin combinarlo con otras opciones")),
                "" => return Err(invalido("Falta una opción de acabado")),
                _ => return Err(invalido(format!("Acabado desconocido «{opcion}»"))),
            };
            if *activa {
                return Err(invalido(format!("Acabado repetido «{opcion}»")));
            }
            *activa = true;
        }
        Ok(acabado)
    }
}

impl fmt::Display for Acabado {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut separador = "";
        for (activo, nombre) in [
            (self.pesos, "pesos"),
            (self.normales, "normales"),
            (self.outline, "outline"),
        ] {
            if activo {
                write!(f, "{separador}{nombre}")?;
                separador = ",";
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EstiloPeinado {
    #[default]
    Largo,
    Bob,
    Corto,
    Coletas,
}

impl FromStr for EstiloPeinado {
    type Err = io::Error;

    fn from_str(valor: &str) -> io::Result<Self> {
        match valor.trim().to_ascii_lowercase().as_str() {
            "largo" => Ok(Self::Largo),
            "bob" => Ok(Self::Bob),
            "corto" => Ok(Self::Corto),
            "coletas" => Ok(Self::Coletas),
            _ => Err(invalido("Elige largo, bob, corto o coletas")),
        }
    }
}

/// Color sRGB y caídas desde la coronilla, en metros.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Peinado {
    pub estilo: EstiloPeinado,
    pub color: [u8; 3],
    pub largo_trasero: f32,
    pub largo_flequillo: f32,
}

impl Default for Peinado {
    fn default() -> Self {
        Self::para_estilo(EstiloPeinado::default())
    }
}

impl Peinado {
    fn para_estilo(estilo: EstiloPeinado) -> Self {
        let (largo_trasero, largo_flequillo) = match estilo {
            EstiloPeinado::Largo => (0.32, 0.13),
            EstiloPeinado::Bob => (0.21, 0.12),
            EstiloPeinado::Corto => (0.14, 0.11),
            EstiloPeinado::Coletas => (0.42, 0.12),
        };
        Self {
            estilo,
            color: [0x50, 0x3c, 0x86],
            largo_trasero,
            largo_flequillo,
        }
    }

    pub(crate) fn validar(self) -> io::Result<()> {
        if !(0.12..=1.0).contains(&self.largo_trasero)
            || !(0.04..=0.25).contains(&self.largo_flequillo)
        {
            return Err(invalido(
                "Largo en metros fuera de rango (trasero 0.12–1, flequillo 0.04–0.25)",
            ));
        }
        Ok(())
    }
}

impl FromStr for Peinado {
    type Err = io::Error;

    fn from_str(valor: &str) -> io::Result<Self> {
        let mut partes = valor.split(',').map(str::trim);
        let error = || invalido("Usa peinado:anime, peinado:bob o peinado:largo,#503C86,0.32,0.13");
        let primero = partes.next().ok_or_else(error)?;
        let (mut p, color) = if primero.eq_ignore_ascii_case("anime") {
            // Conserva también la variante histórica anime,trasero,flequillo.
            (Self::default(), None)
        } else if let Ok(estilo) = primero.parse::<EstiloPeinado>() {
            (Self::para_estilo(estilo), partes.next())
        } else {
            (Self::default(), Some(primero))
        };
        if let Some(color) = color {
            let color = color.strip_prefix('#').unwrap_or(color);
            if color.len() != 6 || !color.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(error());
            }
            for (i, canal) in p.color.iter_mut().enumerate() {
                *canal = u8::from_str_radix(&color[i * 2..i * 2 + 2], 16).map_err(|_| error())?;
            }
        }
        if let Some(largo) = partes.next() {
            p.largo_trasero = largo.parse().map_err(|_| error())?;
        }
        if let Some(largo) = partes.next() {
            p.largo_flequillo = largo.parse().map_err(|_| error())?;
        }
        if partes.next().is_some() {
            return Err(error());
        }
        p.validar()?;
        Ok(p)
    }
}

/// La firma identifica al cuerpo maestro **antes** de aplicar cualquier delta.
/// Con un cuerpo GLB estático, la firma identifica sus bytes originales.
#[derive(Clone, Debug, PartialEq)]
pub struct RecetaPersonaje {
    pub firma_base: u64,
    pub deltas_corporales: Vec<(u32, f32)>,
    pub expresiones: Vec<(u32, f32)>,
    pub piezas: BTreeMap<CategoriaPieza, u32>,
    pub acabado: Acabado,
    pub peinado: Option<Peinado>,
}

impl RecetaPersonaje {
    pub fn nueva(firma_base: u64) -> Self {
        Self {
            firma_base,
            deltas_corporales: Vec::new(),
            expresiones: Vec::new(),
            piezas: BTreeMap::new(),
            acabado: Acabado::default(),
            peinado: None,
        }
    }

    pub fn ids(&self) -> Vec<u32> {
        self.deltas_corporales
            .iter()
            .chain(&self.expresiones)
            .filter(|p| p.1 != 0.0)
            .map(|p| p.0)
            .chain(self.piezas.values().copied())
            .collect()
    }

    /// Comprueba la firma, el tipo de cada ID, su categoría y las intensidades.
    pub fn validar(&self, cuerpo: &Malla, memoria: &Memoria) -> io::Result<()> {
        self.validar_firma(cuerpo.firma_base(), cuerpo.vertices.len(), memoria)
    }

    pub(crate) fn validar_firma(
        &self,
        firma: u64,
        vertices: usize,
        memoria: &Memoria,
    ) -> io::Result<()> {
        if firma != self.firma_base {
            return Err(invalido("La receta corresponde a otro cuerpo maestro"));
        }
        if let Some(peinado) = self.peinado {
            peinado.validar()?;
            if self.piezas.contains_key(&CategoriaPieza::Cabello) {
                return Err(invalido("Elige peinado procedural o una pieza de cabello"));
            }
        }
        let mut vistos = BTreeSet::new();
        for (facial, mezcla) in [(false, &self.deltas_corporales), (true, &self.expresiones)] {
            for &(id, peso) in mezcla {
                if !vistos.insert(id) || !(0.0..=1.0).contains(&peso) {
                    return Err(invalido(format!(
                        "ID repetido o peso fuera de 0..1 en #{id}"
                    )));
                }
                let d = referencia(&recuerdo(memoria, id)?.contenido, facial)
                    .ok_or_else(|| invalido(format!("Tipo de delta incorrecto en #{id}")))?;
                if d.base != firma || d.vertices != vertices {
                    return Err(invalido(format!(
                        "El delta #{id} pertenece a otro cuerpo maestro"
                    )));
                }
            }
        }
        for (&categoria, &id) in &self.piezas {
            let Contenido::PiezaModular {
                categoria: real, ..
            } = recuerdo(memoria, id)?.contenido
            else {
                return Err(invalido(format!("El recuerdo #{id} no es una pieza")));
            };
            if real != categoria {
                return Err(invalido(format!(
                    "La pieza #{id} es de la categoría {real}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn referencias(&self, memoria: &Memoria) -> io::Result<Vec<(ReferenciaDelta, f32)>> {
        let mut referencias = Vec::new();
        for (facial, mezcla) in [(false, &self.deltas_corporales), (true, &self.expresiones)] {
            for &(id, peso) in mezcla {
                if peso == 0.0 {
                    continue;
                }
                let d = referencia(&recuerdo(memoria, id)?.contenido, facial)
                    .ok_or_else(|| invalido("Tipo de delta incorrecto"))?;
                referencias.push((d, peso));
            }
        }
        Ok(referencias)
    }
}

fn referencia(contenido: &Contenido, facial: bool) -> Option<ReferenciaDelta> {
    match (contenido, facial) {
        (Contenido::DeltaMalla(d), false) | (Contenido::Expresion(d), true) => Some(*d),
        _ => None,
    }
}

/// La selección de cuerpo base se resuelve primero, aunque figure al final.
#[derive(Default)]
pub(crate) struct Orden {
    pub piezas: BTreeMap<CategoriaPieza, u32>,
    pub acabado: Acabado,
    peinado: Option<Peinado>,
    cuerpo: Option<String>,
    expresion: Option<String>,
}

impl Orden {
    pub fn leer(texto: &str, memoria: &Memoria) -> io::Result<Self> {
        let mut orden = Self::default();
        for parte in texto.split('|') {
            let (campo, valor) = parte
                .split_once(':')
                .ok_or_else(|| invalido("Usa categoría:etiquetas y separa las secciones con |"))?;
            let clave = campo.trim().to_lowercase();
            let valor = valor.trim();
            if valor.contains(':') || valor.split(',').any(|s| s.trim().is_empty()) {
                return Err(invalido(format!("Consulta inválida en «{parte}»")));
            }
            let repetido = match clave.as_str() {
                "cuerpo" => orden.cuerpo.replace(valor.to_owned()).is_some(),
                "expresion" | "expresión" => orden.expresion.replace(valor.to_owned()).is_some(),
                "peinado" => orden.peinado.replace(valor.parse()?).is_some(),
                "acabado" if orden.acabado != Acabado::default() => true,
                "acabado" => {
                    orden.acabado = valor.parse()?;
                    false
                }
                _ => {
                    let categoria = clave.parse()?;
                    let r = memoria.buscar_pieza(categoria, valor).ok_or_else(|| {
                        invalido(format!("Sin pieza de {categoria} para «{valor}»"))
                    })?;
                    orden.piezas.insert(categoria, r.id).is_some()
                }
            };
            if repetido {
                return Err(invalido(format!("Sección repetida «{clave}»")));
            }
        }
        if orden.peinado.is_some() && orden.piezas.contains_key(&CategoriaPieza::Cabello) {
            return Err(invalido("Elige peinado procedural o una pieza de cabello"));
        }
        Ok(orden)
    }

    pub fn resolver(
        self,
        memoria: &Memoria,
        firma: u64,
        vertices: usize,
    ) -> io::Result<RecetaPersonaje> {
        let mut receta = RecetaPersonaje::nueva(firma);
        receta.piezas = self.piezas;
        receta.acabado = self.acabado;
        receta.peinado = self.peinado;
        for (facial, campo) in [(false, self.cuerpo), (true, self.expresion)] {
            let Some(texto) = campo else { continue };
            if vertices == 0 {
                return Err(invalido(
                    "Para aplicar deltas o expresiones se necesita un cuerpo OBJ",
                ));
            }
            let aceptar = |c: &Contenido| {
                referencia(c, facial).is_some_and(|d| d.base == firma && d.vertices == vertices)
            };
            let destino = if facial {
                &mut receta.expresiones
            } else {
                &mut receta.deltas_corporales
            };
            for grupo in texto.split(',').map(str::trim) {
                let (nombre, peso) = match grupo.rsplit_once('@') {
                    Some((nombre, n)) => (
                        nombre.trim(),
                        n.trim()
                            .parse::<f32>()
                            .map_err(|_| invalido("La intensidad debe estar entre 0 y 1"))?,
                    ),
                    None => (grupo, 1.0),
                };
                if nombre.is_empty() || nombre.contains('@') || !(0.0..=1.0).contains(&peso) {
                    return Err(invalido(format!(
                        "Delta o intensidad inválida en «{grupo}»"
                    )));
                }
                let literal = nombre.to_lowercase();
                let etiquetas = if !facial
                    && !memoria
                        .recuerdos()
                        .iter()
                        .any(|r| aceptar(&r.contenido) && r.etiquetas.contains(&literal))
                {
                    literal.replace(['_', '-'], ",")
                } else {
                    literal
                };
                let (elegidos, faltantes) = match delta_compuesto(memoria, &etiquetas, aceptar) {
                    Some(r) => (vec![r], Vec::new()),
                    None => memoria.resolver(&etiquetas, aceptar),
                };
                if elegidos.is_empty() || !faltantes.is_empty() {
                    let tipo = if facial {
                        "expresión"
                    } else {
                        "delta corporal"
                    };
                    return Err(invalido(format!("Sin {tipo} compatible para «{nombre}»")));
                }
                for r in elegidos {
                    if let Some(&(_, previo)) = destino.iter().find(|p| p.0 == r.id) {
                        if previo != peso {
                            return Err(invalido(format!(
                                "Dos pesos distintos para el recuerdo #{}",
                                r.id
                            )));
                        }
                    } else {
                        destino.push((r.id, peso));
                    }
                }
            }
        }
        receta.validar_firma(firma, vertices, memoria)?;
        if receta.acabado == Acabado::default() && receta.ids().is_empty() {
            return Err(invalido(
                "La orden necesita alguna pieza o un delta con peso positivo",
            ));
        }
        Ok(receta)
    }
}

/// El nombre de un OBJ ingerido identifica un único delta si todas sus
/// etiquetas coinciden. Así, «hombros_anchos» no añade «hombros_estrechos».
fn delta_compuesto<'a>(
    memoria: &'a Memoria,
    etiquetas: &str,
    aceptar: impl Fn(&Contenido) -> bool,
) -> Option<&'a Recuerdo> {
    if !etiquetas.contains(',') {
        return None;
    }
    let palabras: Vec<_> = etiquetas
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if palabras.len() < 2 {
        return None;
    }
    let claves: Vec<_> = palabras
        .iter()
        .map(|s| HiperVector::de_etiqueta(s))
        .collect();
    let consulta = HiperVector::bundle(&claves);
    let puntaje = |r: &Recuerdo| {
        let similitud = 1.0 - consulta.distancia(&r.concepto) as f32 / 1024.0;
        0.1 * similitud + 0.3 * r.peso()
    };
    memoria
        .recuerdos()
        .iter()
        .filter(|r| {
            aceptar(&r.contenido) && palabras.iter().all(|s| r.etiquetas.iter().any(|e| e == s))
        })
        .max_by(|a, b| puntaje(a).total_cmp(&puntaje(b)).then(b.id.cmp(&a.id)))
}

/// El nombre completo se deriva del contenido. Ningún separador o prefijo de
/// volumen procedente del archivo de memoria puede entrar en una ruta de disco.
pub(crate) fn nombre_pieza_valido(ruta: &str, firma: u64) -> bool {
    ruta == format!("{firma:016x}.obj") || ruta == format!("{firma:016x}.glb")
}

fn firma_bytes(datos: &[u8]) -> u64 {
    datos.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

fn directorio(mem: &Path, crear: bool) -> io::Result<PathBuf> {
    let dir = mem.with_file_name("piezas");
    if crear {
        fs::create_dir_all(&dir)?;
    }
    if !fs::symlink_metadata(&dir)?.is_dir()
        || fs::canonicalize(&dir)?.parent()
            != Some(fs::canonicalize(dir.parent().unwrap_or(Path::new(".")))?.as_path())
    {
        return Err(dato(
            "La carpeta piezas debe ser un directorio local sin enlaces",
        ));
    }
    Ok(dir)
}

fn comprobar_copia(ruta: &Path, firma: u64) -> io::Result<()> {
    if !fs::symlink_metadata(ruta)?.is_file() || firma_bytes(&fs::read(ruta)?) != firma {
        return Err(dato("La copia de la pieza está alterada o es un enlace"));
    }
    Ok(())
}

pub(crate) fn localizar(
    mem: &Path,
    memoria: &Memoria,
    id: u32,
    categoria: CategoriaPieza,
) -> io::Result<(PathBuf, u64)> {
    let Contenido::PiezaModular {
        categoria: real,
        ruta_relativa,
        firma_archivo,
    } = &recuerdo(memoria, id)?.contenido
    else {
        return Err(invalido("Se esperaba una pieza modular"));
    };
    if *real != categoria || !nombre_pieza_valido(ruta_relativa, *firma_archivo) {
        return Err(dato("Referencia de pieza incompatible"));
    }
    let ruta = directorio(mem, false)?.join(ruta_relativa);
    comprobar_copia(&ruta, *firma_archivo)?;
    Ok((ruta, *firma_archivo))
}

pub(crate) fn almacenar(
    mem: &Path,
    categoria: CategoriaPieza,
    origen: &Path,
) -> io::Result<Contenido> {
    let ext = origen.extension().unwrap_or_default().to_ascii_lowercase();
    if (ext != "obj" && ext != "glb" && ext != "vrm") || !origen.is_file() {
        return Err(invalido(
            "Se requiere una pieza .obj, .glb o .vrm existente",
        ));
    }
    let datos = fs::read(origen)?;
    // VRM contiene un GLB 2.0. La copia conserva todos los bytes y adopta
    // la extensión interna de DOTO4 para compartir el registro con su GLB.
    let formato = if ext == "glb" || ext == "vrm" {
        validar_glb(&datos, categoria)?;
        "glb"
    } else {
        let malla = Malla::parsear(datos.as_slice())?;
        if !malla.tiene_caras() {
            return Err(dato("La pieza OBJ necesita al menos una cara"));
        }
        "obj"
    };
    let firma_archivo = firma_bytes(&datos);
    let ruta_relativa = format!("{firma_archivo:016x}.{formato}");
    let ruta = directorio(mem, true)?.join(&ruta_relativa);
    match atomico(&ruta, false, |f| f.write_all(&datos)) {
        Ok(()) => (),
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        Err(e) => return Err(e),
    }
    comprobar_copia(&ruta, firma_archivo)?;
    Ok(Contenido::PiezaModular {
        categoria,
        ruta_relativa,
        firma_archivo,
    })
}

/// Valida el contenedor GLB 2.0 y limita sus recursos a los datos incrustados.
/// Blender interpreta la geometría y vuelve a comprobar las URI al importar.
fn validar_glb(datos: &[u8], categoria: CategoriaPieza) -> io::Result<()> {
    let error = || dato("Contenedor GLB 2.0 incompleto o inválido");
    let entero = |bytes: &[u8]| -> io::Result<usize> {
        let n: [u8; 4] = bytes
            .get(..4)
            .ok_or_else(error)?
            .try_into()
            .map_err(|_| error())?;
        Ok(u32::from_le_bytes(n) as usize)
    };
    if datos.len() < 20 || &datos[..8] != b"glTF\x02\0\0\0" || entero(&datos[8..])? != datos.len() {
        return Err(error());
    }
    let mut resto = &datos[12..];
    let mut primero = true;
    while !resto.is_empty() {
        let n = entero(resto)?;
        if resto.len() < 8 || n % 4 != 0 || n > resto.len() - 8 {
            return Err(error());
        }
        let json = &resto[4..8] == b"JSON";
        if json != primero {
            return Err(error());
        }
        if primero {
            let texto = std::str::from_utf8(&resto[8..8 + n])
                .map_err(|_| error())?
                .trim();
            if !texto.starts_with('{') || !texto.ends_with('}') || !texto.contains("\"asset\"") {
                return Err(error());
            }
            let (malla, esqueleto) = validar_recursos(texto)?;
            if !(malla || categoria == CategoriaPieza::Esqueleto && esqueleto) {
                return Err(dato(
                    "El GLB carece de geometría o de una armadura compatible",
                ));
            }
        }
        primero = false;
        resto = &resto[8 + n..];
    }
    Ok(())
}

// Solo se inspeccionan claves y el inicio de su valor. Se descartan listas
// vacías y nombres en textos libres. Blender valida los índices al importar.
fn validar_recursos(mut json: &str) -> io::Result<(bool, bool)> {
    let (mut mallas, mut primitivas, mut posiciones) = (false, false, false);
    let (mut pieles, mut articulaciones) = (false, false);
    while let Some((_, cadena)) = json.split_once('"') {
        let mut escape = false;
        let fin = cadena
            .bytes()
            .position(|b| {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    return true;
                }
                false
            })
            .ok_or_else(|| dato("Cadena sin cerrar en la pieza GLB"))?;
        let clave = &cadena[..fin];
        json = &cadena[fin + 1..];
        if let Some(valor) = json.trim_start().strip_prefix(':') {
            if clave.contains('\\') {
                return Err(dato("Las claves GLB deben estar escritas sin escapes"));
            }
            let valor = valor.trim_start();
            let primero = valor.strip_prefix('[').unwrap_or_default().trim_start();
            match clave {
                "uri" if !valor.starts_with("\"data:") => {
                    return Err(dato(
                        "El GLB contiene recursos externos. Incrústalos antes de registrar",
                    ));
                }
                "meshes" => mallas |= primero.starts_with('{'),
                "primitives" => primitivas |= primero.starts_with('{'),
                "POSITION" => posiciones |= valor.starts_with(|c: char| c.is_ascii_digit()),
                "skins" => pieles |= primero.starts_with('{'),
                "joints" => articulaciones |= primero.starts_with(|c: char| c.is_ascii_digit()),
                _ => {}
            }
        }
    }
    Ok((mallas && primitivas && posiciones, pieles && articulaciones))
}

#[cfg(test)]
mod tests {
    use super::*;
    use CategoriaPieza::*;

    #[test]
    fn estilos_de_peinado_conservan_los_valores_clasicos_y_serializan_el_estilo() -> io::Result<()>
    {
        assert_eq!("anime".parse::<Peinado>()?, Peinado::default());
        assert_eq!("anime,0.32,0.13".parse::<Peinado>()?, Peinado::default());
        for (nombre, estilo, largos) in [
            ("largo", EstiloPeinado::Largo, (0.32, 0.13)),
            ("bob", EstiloPeinado::Bob, (0.21, 0.12)),
            ("corto", EstiloPeinado::Corto, (0.14, 0.11)),
            ("coletas", EstiloPeinado::Coletas, (0.42, 0.12)),
        ] {
            assert_eq!(nombre.parse::<EstiloPeinado>()?, estilo);
            let p = nombre.parse::<Peinado>()?;
            assert_eq!(p.estilo, estilo);
            assert_eq!(p.color, [0x50, 0x3C, 0x86]);
            assert_eq!((p.largo_trasero, p.largo_flequillo), largos);
            assert_eq!(serde_json::to_value(p)?["estilo"], nombre);
            for sufijo in ["#AB10F0", "#AB10F0,0.12", "#AB10F0,0.12,0.25"] {
                let q: Peinado = format!("{nombre},{sufijo}").parse()?;
                assert_eq!(q.estilo, estilo);
                assert_eq!(q.color, [171, 16, 240]);
                assert_eq!(
                    q.largo_trasero,
                    if sufijo.contains(',') { 0.12 } else { largos.0 }
                );
                assert_eq!(
                    q.largo_flequillo,
                    if sufijo.ends_with("0.25") {
                        0.25
                    } else {
                        largos.1
                    }
                );
            }
        }
        assert_eq!("#123456".parse::<Peinado>()?, "largo,#123456".parse()?);
        assert_eq!(
            "123456,1,0.04".parse::<Peinado>()?,
            "largo,#123456,1,0.04".parse()?
        );
        Ok(())
    }

    #[test]
    fn estilos_rechazan_campos_invalidos_y_pieza_de_cabello_simultanea() -> io::Result<()> {
        for mal in [
            "",
            "desconocido",
            "punk,#0A0B0C",
            "bob,",
            "corto, ,0.2",
            "coletas,#ababag",
            "largo,#aabbcc,,0.11",
            "bob,#123456,",
            "bob,#123456,0.119",
            "coletas,#123456,1.01",
            "corto,#abcdef,1,0.039",
            "largo,#abcdef,0.22,0.251",
            "bob,#abcdee,0.2,0.1,extra",
        ] {
            assert!(mal.parse::<Peinado>().is_err(), "{mal}");
        }
        let mut m = Memoria::default();
        m.aprender(
            "pieza",
            Contenido::PiezaModular {
                categoria: Cabello,
                ruta_relativa: "0000000000000001.glb".into(),
                firma_archivo: 1,
            },
        )?;
        assert!(Orden::leer("cabello:pieza", &m).is_ok());
        for estilo in ["largo", "bob", "corto", "coletas"] {
            assert!(Orden::leer(&format!("cabello:pieza | peinado:{estilo}"), &m).is_err());
            assert!(Orden::leer(&format!("peinado:{estilo} | cabello:pieza"), &m).is_err());
        }
        Ok(())
    }

    #[test]
    fn peinado_acepta_srgb_y_rechaza_medidas_invalidas() -> io::Result<()> {
        let p: Peinado = "#a03BB0,0.36,0.11".parse()?;
        assert_eq!(p.color, [160, 59, 176]);
        assert_eq!((p.largo_trasero, p.largo_flequillo), (0.36, 0.11));
        let memoria = Memoria::default();
        let receta =
            Orden::leer("peinado:anime | acabado:anime", &memoria)?.resolver(&memoria, 0, 0)?;
        assert_eq!(receta.peinado, Some(Peinado::default()));
        assert!(Orden::leer("peinado:anime | peinado:111111", &memoria).is_err());
        for entrada in [
            "12",
            "rogue!",
            "##AABBCC",
            "#AAAAAA,NaN",
            "abcdef,-1",
            "1234FF,0.3,inf",
            "123456,0.3,0.11,0",
            "abcdef,0.45,0.001",
        ] {
            assert!(entrada.parse::<Peinado>().is_err(), "{entrada}");
        }
        Ok(())
    }

    #[test]
    fn anime_equivale_a_los_tres_acabados_sobre_el_maestro() -> io::Result<()> {
        let memoria = Memoria::default();
        let resolver = |q| Orden::leer(q, &memoria)?.resolver(&memoria, 42, 3);
        let anime = resolver("acabado:anime")?;
        assert_eq!(anime, resolver("acabado:pesos,normales,outline")?);
        assert_eq!(anime.acabado, Acabado::ANIME);
        assert_eq!(anime.acabado.to_string(), "pesos,normales,outline");
        assert!(anime.ids().is_empty());
        assert_eq!(anime.firma_base, 42);
        assert!(anime.validar_firma(41, 3, &memoria).is_err());
        Ok(())
    }

    #[test]
    fn acabado_parcial_conserva_piezas_y_no_altera_ordenes_previas() -> io::Result<()> {
        let mut memoria = Memoria::default();
        let pelo = memoria.aprender(
            "corto",
            Contenido::PiezaModular {
                categoria: Cabello,
                ruta_relativa: "0000000000000001.glb".into(),
                firma_archivo: 1,
            },
        )?;
        let resolver = |q| Orden::leer(q, &memoria)?.resolver(&memoria, 42, 3);
        let mut original = resolver("cabello:corto")?;
        assert_eq!(original.acabado, Acabado::default());
        assert_eq!(original.acabado.to_string(), "");
        original.acabado.pesos = true;
        original.acabado.outline = true;
        let parcial = resolver("cabello:corto | acabado:pesos,outline")?;
        assert_eq!(parcial, original);
        assert_eq!(parcial.ids(), [pelo]);
        assert_eq!(
            parcial,
            resolver("Acabado: OUTLINE, pesos | cabello:corto")?
        );
        assert_eq!(parcial.acabado.to_string(), "pesos,outline");
        Ok(())
    }

    #[test]
    fn rechaza_acabados_vacios_desconocidos_ambiguos_o_duplicados() {
        let memoria = Memoria::default();
        for opciones in [
            "",
            " ",
            "piel",
            "outline@0.25",
            ",pesos",
            "pesos,",
            "normales,,outline",
            "pesos,PESOS",
            "normales,normales",
            "outline,pesos,outline",
            "anime,anime",
            "anime,pesos",
            "normales,anime",
        ] {
            assert!(opciones.parse::<Acabado>().is_err(), "{opciones}");
            assert!(
                Orden::leer(&format!("acabado:{opciones}"), &memoria).is_err(),
                "{opciones}"
            );
        }
        for orden in [
            "acabado:anime | acabado:anime",
            "acabado:pesos | ACABADO:outline",
            "acabado:anime:pesos",
        ] {
            assert!(Orden::leer(orden, &memoria).is_err(), "{orden}");
        }
    }

    #[test]
    fn categorias_y_rutas_controladas() {
        for categoria in CategoriaPieza::TODAS {
            assert_eq!(
                categoria.to_string().parse::<CategoriaPieza>().unwrap(),
                categoria
            );
        }
        assert_eq!(
            "RopaSuperior".parse::<CategoriaPieza>().unwrap(),
            RopaSuperior
        );
        assert_eq!(
            "anatomía_extra".parse::<CategoriaPieza>().unwrap(),
            AnatomiaExtra
        );
        assert!("pieza libre".parse::<CategoriaPieza>().is_err());
        assert!(nombre_pieza_valido("00000000000000ac.glb", 172));
        for ruta in [
            "../00000000000000ac.obj",
            "C:/externa.glb",
            "00000000000000ac.glb:x",
            "0000000000000000.obj",
        ] {
            assert!(!nombre_pieza_valido(ruta, 172));
        }
    }

    #[test]
    fn rechaza_recursos_glb_externos_y_truncados() {
        assert!(validar_recursos(r#"{"images":[{"uri":"data:image/png;base64,AA=="}]}"#).is_ok());
        assert!(validar_recursos(r#"{"buffers":[{"uri" : "../otro.bin"}]}"#).is_err());
        assert!(validar_recursos(r#"{"\u0075ri":"C:/externo"}"#).is_err());
        assert!(validar_glb(b"glTF\x02\0\0\0", Ojos).is_err());
        let mut glb = glb_prueba(
            r#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}"#,
        );
        assert!(validar_glb(&glb, Ojos).is_ok());
        glb.pop();
        assert!(validar_glb(&glb, Ojos).is_err());
    }

    fn glb_prueba(json: &str) -> Vec<u8> {
        let n = json.len().next_multiple_of(4) as u32;
        let mut glb = b"glTF\x02\0\0\0".to_vec();
        glb.extend_from_slice(&(n + 20).to_le_bytes());
        glb.extend_from_slice(&n.to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(json.as_bytes());
        glb.resize(n as usize + 20, b' ');
        glb
    }

    // Triángulo en GLB con una extensión de VRoid y posiciones binarias.
    // Se comprueba el contenedor y su conservación, no la semántica del avatar.
    fn vrm_prueba() -> Vec<u8> {
        let mut datos = glb_prueba(
            r#"{
            "asset":{"version":"2.0"},
            "extensionsUsed":["VRMC_vrm"],
            "extensions":{"VRMC_vrm":{"specVersion":"1.0"}},
            "scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,
                "type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
            "bufferViews":[{"buffer":0,"byteLength":36}],
            "buffers":[{"byteLength":36}]
        }"#,
        );
        datos.extend_from_slice(&36u32.to_le_bytes());
        datos.extend_from_slice(b"BIN\0");
        for x in [0f32, 0., 0., 1., 0., 0., 0., 1., 0.] {
            datos.extend_from_slice(&x.to_le_bytes());
        }
        let n = datos.len() as u32;
        datos[8..12].copy_from_slice(&n.to_le_bytes());
        datos
    }

    struct SesionVrm(PathBuf);

    impl SesionVrm {
        fn nueva(nombre: &str) -> io::Result<Self> {
            let ruta =
                std::env::temp_dir().join(format!("doto-vrm-{nombre}-{}", std::process::id()));
            fs::create_dir(&ruta)?;
            Ok(Self(ruta))
        }

        fn abrir(&self) -> io::Result<crate::Cerebro> {
            crate::Cerebro::con_rutas(
                self.0.join("base.obj"),
                self.0.join("salidas"),
                self.0.join("doto.mem"),
            )
        }
    }

    impl Drop for SesionVrm {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn registra_vrm_y_glb_como_una_sola_copia_doto4() -> io::Result<()> {
        let sesion = SesionVrm::nueva("registro")?;
        let mut c = sesion.abrir()?;
        let datos = vrm_prueba();
        for (ext, etiqueta) in [("VRM", "vroid"), ("vrm", "avatar"), ("glb", "otro")] {
            let origen = sesion.0.join(format!("personaje prueba.{ext}"));
            fs::write(&origen, &datos)?;
            assert_eq!(c.registrar_pieza(CuerpoBase, etiqueta, &origen)?, 1);
            assert_eq!(fs::read(&origen)?, datos);
            fs::remove_file(origen)?;
        }
        let memoria = sesion.0.join("doto.mem");
        assert!(fs::read_to_string(&memoria)?.starts_with("DOTO4\n"));
        let c = sesion.abrir()?;
        assert_eq!(c.estado().recuerdos().len(), 1);
        let (ruta, firma) = localizar(&memoria, c.estado(), 1, CuerpoBase)?;
        assert_eq!(
            ruta,
            sesion.0.join("piezas").join(format!("{firma:016x}.glb"))
        );
        assert_eq!(fs::read_dir(sesion.0.join("piezas"))?.count(), 1);
        assert_eq!(fs::read(ruta)?, datos);
        let receta = c.resolver_receta("cuerpo_base:vroid | acabado:anime")?;
        assert_eq!(receta.firma_base, firma);
        assert_eq!(receta.ids(), [1]);
        assert_eq!(receta.acabado, Acabado::ANIME);
        Ok(())
    }

    #[test]
    fn rechaza_vrm_invalido_truncado_o_con_recursos_externos_antes_de_guardar() -> io::Result<()> {
        let sesion = SesionVrm::nueva("invalido")?;
        let mut c = sesion.abrir()?;
        let origen = sesion.0.join("entrada.vrm");
        let mut truncado = vrm_prueba();
        truncado.pop();
        let externo = glb_prueba(
            r#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"images":[{"uri":"../fuera.png"}]}"#,
        );
        for datos in [b"v 0 0 0".to_vec(), truncado, externo] {
            fs::write(&origen, datos)?;
            let error = c
                .registrar_pieza(CuerpoBase, "fallido", &origen)
                .unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        }
        assert!(c.estado().recuerdos().is_empty());
        assert!(!sesion.0.join("piezas").exists());
        assert!(!sesion.0.join("doto.mem").exists());
        Ok(())
    }

    #[test]
    fn glb_exige_geometria_salvo_para_armaduras() {
        for json in [
            r#"{"asset":{"version":"2.0"}}"#,
            r#"{"asset":{"version":"2.0"},"meshes":[],"skins":[{"joints":[]}]}"#,
            r#"{"asset":{"version":"2.0"},"meshes":[{"primitives":[]}]}"#,
        ] {
            let glb = glb_prueba(json);
            for categoria in CategoriaPieza::TODAS {
                assert!(validar_glb(&glb, categoria).is_err());
            }
        }
        let rig = glb_prueba(
            r#"{"asset":{"version":"2.0"},"nodes":[{"name":"raiz"}],"skins":[{"joints":[0]}]}"#,
        );
        assert!(validar_glb(&rig, Esqueleto).is_ok());
        assert!(validar_glb(&rig, Cabello).is_err());
    }

    #[test]
    fn nombre_compuesto_evita_combinar_deltas_opuestos() -> io::Result<()> {
        let mut m = Memoria::default();
        let delta = |huella| {
            Contenido::DeltaMalla(ReferenciaDelta {
                base: 1,
                vertices: 3,
                huella,
            })
        };
        let estrechos = m.aprender("hombros,estrechos", delta(1))?;
        let anchos = m.aprender("hombros,anchos", delta(2))?;
        let alto = m.aprender("alto", delta(3))?;
        for _ in 0..10 {
            m.evaluar(&[estrechos], true)?;
        }
        let resolver = |q| Orden::leer(q, &m)?.resolver(&m, 1, 3);
        assert_eq!(resolver("cuerpo:hombros")?.ids(), [estrechos]);
        assert_eq!(
            resolver("cuerpo:HOMBROS_anchos@0.75,alto")?.deltas_corporales,
            [(anchos, 0.75), (alto, 1.0)]
        );
        assert_eq!(resolver("cuerpo:hombros-anchos")?.ids(), [anchos]);
        Ok(())
    }

    #[test]
    fn peso_cero_se_valida_pero_no_se_lee_ni_se_vota() -> io::Result<()> {
        let mut m = Memoria::default();
        let d = ReferenciaDelta {
            base: 1,
            vertices: 3,
            huella: 1,
        };
        let alto = m.aprender("alto", Contenido::DeltaMalla(d))?;
        let gesto = m.aprender(
            "serio",
            Contenido::Expresion(ReferenciaDelta { huella: 2, ..d }),
        )?;
        let resolver = |q| Orden::leer(q, &m)?.resolver(&m, 1, 3);
        let mut r = resolver("cuerpo:alto | expresion:serio@0")?;
        assert_eq!(r.ids(), [alto]);
        assert_eq!(r.referencias(&m)?, [(d, 1.0)]);
        assert_eq!(resolver("cuerpo:alto@0 | expresion:serio")?.ids(), [gesto]);
        assert!(resolver("cuerpo:alto@0 | expresion:serio@0").is_err());
        assert!(resolver("cuerpo:alto | expresion:desconocido@0").is_err());
        r.expresiones[0].0 = 999;
        assert!(r.validar_firma(1, 3, &m).is_err());
        Ok(())
    }

    #[test]
    fn receta_exige_firmas_tipos_y_pesos_correctos() -> io::Result<()> {
        let cuerpo = Malla::parsear(&b"v 0 0 0\nv 1 2 0\nv 0 1 2\nf 1 2 3\n"[..])?;
        let firma = cuerpo.firma_base();
        let d = ReferenciaDelta {
            base: firma,
            vertices: 3,
            huella: 37,
        };
        let mut m = Memoria::default();
        let alto = m.aprender("atletico,alto", Contenido::DeltaMalla(d))?;
        let gesto = m.aprender("serio", Contenido::Expresion(d))?;
        let ajeno = m.aprender(
            "triste",
            Contenido::Expresion(ReferenciaDelta {
                base: firma ^ 1,
                ..d
            }),
        )?;
        let pelo = m.aprender(
            "corto",
            Contenido::PiezaModular {
                categoria: Cabello,
                ruta_relativa: "0000000000000001.obj".into(),
                firma_archivo: 1,
            },
        )?;
        let resolver = |q| Orden::leer(q, &m)?.resolver(&m, firma, cuerpo.vertices.len());
        let mut r = resolver("cuerpo:atletico_alto@0.75 | expresion:serio@0.5 | cabello:corto")?;
        assert_eq!(r.ids(), [alto, gesto, pelo]);
        assert_eq!(r.deltas_corporales, [(alto, 0.75)]);
        assert_eq!(r.expresiones, [(gesto, 0.5)]);
        r.validar(&cuerpo, &m)?;
        for orden in [
            "cuerpo:alto@NaN",
            "cabello:corto|cabello:corto",
            "expresion:triste",
            "expresion:",
            "camisa",
            "cuerpo:alto,,alto",
            "ojos:corto",
        ] {
            assert!(resolver(orden).is_err(), "{orden}");
        }
        r.expresiones[0].0 = ajeno;
        assert!(r.validar(&cuerpo, &m).is_err());
        r.expresiones.clear();
        r.deltas_corporales[0].0 = gesto;
        assert!(r.validar(&cuerpo, &m).is_err());
        r.deltas_corporales.clear();
        r.piezas.insert(Calzado, pelo);
        assert!(r.validar(&cuerpo, &m).is_err());
        Ok(())
    }
}

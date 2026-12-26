//! Resolución síncrona. Un proveedor propone, el juez comprueba y solo
//! entonces el cerebro publica una transacción DOTO4.
use crate::cerebro::{comprobar_etiquetas, Cerebro};
use crate::juez;
use crate::maestros::{Maestro, RespuestaMaestro, RevisorVisual, LIMITE_IMAGENES};
use crate::memoria::{normalizar, Contenido, Recuerdo};
use crate::operaciones::{preparar_script, INSTRUCCIONES};
use std::fs::File;
use std::io::{self, Error, ErrorKind, Read};
use std::path::{Path, PathBuf};

const META: &str = "# doto.objetivo.v1 ";
const MAX_PROPUESTA: usize = 8192;
// Cada tres bytes ocupan cuatro caracteres, incluido el relleno del último grupo.
const MAX_PNG: u64 = (8 * 1024 * 1024 / 4) * 3;

fn base64(datos: &[u8]) -> String {
    const ALFABETO: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut salida = String::with_capacity(datos.len().div_ceil(3) * 4);
    for grupo in datos.chunks(3) {
        let a = grupo[0];
        let b = grupo.get(1).copied().unwrap_or(0);
        let c = grupo.get(2).copied().unwrap_or(0);
        salida.push(ALFABETO[(a >> 2) as usize] as char);
        salida.push(ALFABETO[(((a & 3) << 4) | (b >> 4)) as usize] as char);
        salida.push(if grupo.len() >= 2 {
            ALFABETO[(((b & 15) << 2) | (c >> 6)) as usize] as char
        } else {
            '='
        });
        salida.push(if grupo.len() == 3 {
            ALFABETO[(c & 63) as usize] as char
        } else {
            '='
        });
    }
    salida
}

fn crc_png(bloque: &[u8]) -> [u8; 4] {
    let mut crc = u32::MAX;
    for &byte in bloque {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ if crc & 1 == 1 { 0xedb8_8320 } else { 0 };
        }
    }
    (!crc).to_be_bytes()
}

// Comprueba la estructura del contenedor sin descomprimir los píxeles.
fn png_valido(datos: &[u8]) -> bool {
    let Some(mut resto) = datos.strip_prefix(b"\x89PNG\r\n\x1a\n") else {
        return false;
    };
    let mut cabecera = false;
    let mut pixeles = false;
    while resto.len() >= 12 {
        let n = u32::from_be_bytes([resto[0], resto[1], resto[2], resto[3]]) as usize;
        if n > resto.len() - 12 || crc_png(&resto[4..8 + n]) != resto[8 + n..12 + n] {
            return false;
        }
        let tipo = &resto[4..8];
        let bloque = &resto[8..8 + n];
        resto = &resto[12 + n..];
        match tipo {
            b"IHDR" if !cabecera && n == 13 => {
                if bloque[..4] == [0; 4]
                    || bloque[4..8] == [0; 4]
                    || bloque[10..12] != [0; 2]
                    || bloque[12] > 1
                    || !matches!(
                        (bloque[9], bloque[8]),
                        (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) | (2 | 4 | 6, 8 | 16)
                    )
                {
                    return false;
                }
                cabecera = true;
            }
            b"IHDR" => return false,
            _ if !cabecera => return false,
            b"IDAT" => pixeles |= n > 0,
            b"IEND" => return n == 0 && pixeles && resto.is_empty(),
            _ => {}
        }
    }
    false
}

fn leer_png(ruta: &Path) -> io::Result<Vec<u8>> {
    let archivo = File::open(ruta)?;
    let info = archivo.metadata()?;
    let limite = || Error::new(ErrorKind::InvalidInput, "El PNG supera los 8 MiB en Base64");
    if !info.is_file() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "Se requiere un archivo PNG",
        ));
    }
    if info.len() > MAX_PNG {
        return Err(limite());
    }
    // El archivo podría crecer entre la comprobación de metadatos y la lectura.
    let mut datos = Vec::with_capacity(info.len() as usize);
    archivo.take(MAX_PNG + 1).read_to_end(&mut datos)?;
    if datos.len() as u64 > MAX_PNG {
        return Err(limite());
    }
    if !png_valido(&datos) {
        return Err(Error::new(
            ErrorKind::InvalidData,
            "PNG inválido o incompleto",
        ));
    }
    Ok(datos)
}

fn meta_visual(objetivo: &str, datos: &[u8]) -> String {
    // La huella FNV-1a depende del contenido, nunca de la ruta. La clave
    // empieza con un salto de línea que el trim de una meta textual elimina.
    let firma = datos.iter().fold(0xcbf29ce484222325_u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("\nPNG:{firma:016x}\n{objetivo}")
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Nivel {
    Memoria,
    Local,
    Nube,
}

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub struct Estadisticas {
    pub memoria: usize,
    pub local: usize,
    pub escaladas: usize,
    pub nube: usize,
    pub fallidas: usize,
    pub revisiones_aprobadas: usize,
    pub revisiones_rechazadas: usize,
}

#[derive(Debug)]
pub struct Resolucion {
    pub nivel: Nivel,
    pub id: u32,
    pub propuesta: RespuestaMaestro,
    pub intentos_locales: usize,
    pub archivos: Vec<PathBuf>,
    pub observaciones_visuales: Option<String>,
}

/// El juez recibe la propuesta ya preparada. Un error impide el guardado y
/// su texto se utiliza como corrección en el siguiente intento.
pub trait JuezValidacion {
    fn validar(
        &self,
        cerebro: &Cerebro,
        objetivo: &str,
        propuesta: &RespuestaMaestro,
    ) -> io::Result<Vec<PathBuf>>;

    /// Los jueces que no publican archivos pueden reutilizar la misma validación.
    fn revalidar(
        &self,
        cerebro: &Cerebro,
        objetivo: &str,
        propuesta: &RespuestaMaestro,
    ) -> io::Result<Vec<PathBuf>> {
        self.validar(cerebro, objetivo, propuesta)
    }
}

pub struct JuezBlender;

impl JuezValidacion for JuezBlender {
    fn validar(
        &self,
        cerebro: &Cerebro,
        _objetivo: &str,
        propuesta: &RespuestaMaestro,
    ) -> io::Result<Vec<PathBuf>> {
        match propuesta {
            RespuestaMaestro::ScriptBpy(codigo) => {
                juez::validar_script(cerebro.base(), codigo)?;
                Ok(Vec::new())
            }
            RespuestaMaestro::Receta(orden) => Ok(cerebro.ensamblar(orden)?.archivos()),
        }
    }

    fn revalidar(
        &self,
        cerebro: &Cerebro,
        objetivo: &str,
        propuesta: &RespuestaMaestro,
    ) -> io::Result<Vec<PathBuf>> {
        let RespuestaMaestro::Receta(orden) = propuesta else {
            return self.validar(cerebro, objetivo, propuesta);
        };
        let clave = cerebro.huella_receta(orden)?;
        if let Some(archivos) = juez::revalidar_salida(cerebro.salidas(), clave)? {
            return Ok(archivos);
        }
        // Las sesiones heredadas no tienen sello. Se comprueban con Blender
        // en el área temporal del proceso, sin publicar otra salida en la sesión.
        cerebro.probar_receta(orden)?;
        Ok(Vec::new())
    }
}

pub struct Razonador<'a> {
    juez: &'a dyn JuezValidacion,
    local: Option<&'a dyn Maestro>,
    nube: Option<&'a dyn Maestro>,
    revisor_local: Option<&'a dyn RevisorVisual>,
    revisor_nube: Option<&'a dyn RevisorVisual>,
    pub max_intentos_local: usize,
    /// Peso bayesiano de Doto. Una validación automática aporta 0.556 sin votos humanos.
    pub confianza_minima: f32,
    estadisticas: Estadisticas,
}

impl<'a> Razonador<'a> {
    pub fn nuevo(
        juez: &'a dyn JuezValidacion,
        local: Option<&'a dyn Maestro>,
        nube: Option<&'a dyn Maestro>,
    ) -> Self {
        Self {
            juez,
            local,
            nube,
            revisor_local: None,
            revisor_nube: None,
            max_intentos_local: 3,
            confianza_minima: 0.55,
            estadisticas: Estadisticas::default(),
        }
    }

    /// Sin revisores se mantiene el flujo previo. La nube solo puede ver imágenes
    /// en una llamada a razonar_con_imagen, nunca por una consulta anterior.
    pub fn con_revisores(
        mut self,
        local: Option<&'a dyn RevisorVisual>,
        nube: Option<&'a dyn RevisorVisual>,
    ) -> Self {
        self.revisor_local = local;
        self.revisor_nube = nube;
        self
    }

    pub fn estadisticas(&self) -> Estadisticas {
        self.estadisticas
    }

    pub fn razonar(
        &mut self,
        cerebro: &mut Cerebro,
        etiquetas: &str,
        objetivo: &str,
    ) -> io::Result<Resolucion> {
        self.iniciar(cerebro, etiquetas, objetivo, None)
    }

    /// Usa explícitamente un PNG para esta tarea. Si es necesario, el tutor
    /// y la nube seleccionada reciben la misma referencia. Solo se guarda su huella.
    pub fn razonar_con_imagen(
        &mut self,
        cerebro: &mut Cerebro,
        etiquetas: &str,
        objetivo: &str,
        ruta_png: &Path,
    ) -> io::Result<Resolucion> {
        self.iniciar(cerebro, etiquetas, objetivo, Some(ruta_png))
    }

    fn iniciar(
        &mut self,
        cerebro: &mut Cerebro,
        etiquetas: &str,
        objetivo: &str,
        ruta_png: Option<&Path>,
    ) -> io::Result<Resolucion> {
        comprobar_etiquetas(etiquetas)?;
        let objetivo = objetivo.trim();
        if objetivo.is_empty()
            || objetivo.len() > 8192
            || etiquetas.len() > 1024
            || !(0.0..=1.0).contains(&self.confianza_minima)
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "Revisa objetivo, etiquetas y umbral de confianza",
            ));
        }
        let datos = ruta_png.map(leer_png).transpose()?;
        let resultado = self.resolver(cerebro, etiquetas, objetivo, datos.as_deref());
        match &resultado {
            Ok(r) => match r.nivel {
                Nivel::Memoria => self.estadisticas.memoria += 1,
                Nivel::Local => self.estadisticas.local += 1,
                Nivel::Nube => self.estadisticas.nube += 1,
            },
            Err(_) => self.estadisticas.fallidas += 1,
        }
        resultado.map_err(|e| Error::new(e.kind(), diagnostico_nube(&e.to_string())))
    }

    fn resolver(
        &mut self,
        cerebro: &mut Cerebro,
        etiquetas: &str,
        objetivo: &str,
        png: Option<&[u8]>,
    ) -> io::Result<Resolucion> {
        let mut fallos = Vec::new();
        let mut intentos = 0;
        // Exigir todas las etiquetas evita ejecutar un bloque por una coincidencia parcial.
        // Las habilidades de esta versión también deben coincidir en el objetivo.
        let claves = normalizar(etiquetas);
        let meta_png = png.map(|datos| meta_visual(objetivo, datos));
        let meta = meta_png.as_deref().unwrap_or(objetivo);
        let mut candidatos: Vec<_> = cerebro
            .estado()
            .recuerdos()
            .iter()
            .filter(|r| {
                r.peso() >= self.confianza_minima && claves.iter().all(|e| r.etiquetas.contains(e))
            })
            .filter_map(|r| {
                recuperar(r, meta)
                    .filter(|(especifica, _)| *especifica || png.is_none())
                    .map(|(especifica, propuesta)| (especifica, r, propuesta))
            })
            .collect();
        candidatos.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.peso().total_cmp(&a.1.peso()))
        });
        for (_, r, propuesta) in candidatos {
            match self.juez.revalidar(cerebro, objetivo, &propuesta) {
                Ok(archivos) => {
                    return Ok(Resolucion {
                        nivel: Nivel::Memoria,
                        id: r.id,
                        propuesta,
                        intentos_locales: 0,
                        archivos,
                        observaciones_visuales: None,
                    })
                }
                Err(e) => fallos.push(limpiar_lineas(&format!("Memoria #{}: {e}", r.id))),
            }
        }

        // Codificar una sola vez y únicamente si el nivel 1 no resolvió la tarea.
        let imagen = png.map(base64);
        let inicio_local = fallos.len();
        let mut anterior = String::new();
        if let Some(tutor) = self.local {
            for intento in 1..=self.max_intentos_local {
                intentos = intento;
                let consulta =
                    consultar_texto(etiquetas, objetivo, imagen.is_some(), &fallos, &anterior);
                let nueva = match tutor.consultar(&consulta, imagen.as_deref()) {
                    Ok(nueva) => nueva,
                    Err(e) => {
                        fallos.push(limpiar_lineas(&format!(
                            "Tutor local, intento {intento}: {e}"
                        )));
                        // Un JSON defectuoso se puede corregir. Un servidor apagado no.
                        if e.kind() != ErrorKind::InvalidData {
                            break;
                        }
                        continue;
                    }
                };
                anterior = if longitud(&nueva) <= MAX_PROPUESTA {
                    limpiar_lineas(&serde_json::to_string(&nueva)?)
                } else {
                    String::new()
                };
                match self.comprobar(cerebro, objetivo, nueva) {
                    Ok((propuesta, archivos)) => {
                        match self.revisar(
                            Nivel::Local,
                            objetivo,
                            &propuesta,
                            &archivos,
                            imagen.as_deref(),
                        ) {
                            Ok(observaciones_visuales) => {
                                return absorber(
                                    cerebro,
                                    etiquetas,
                                    meta,
                                    Resolucion {
                                        nivel: Nivel::Local,
                                        id: 0,
                                        propuesta,
                                        intentos_locales: intentos,
                                        archivos,
                                        observaciones_visuales,
                                    },
                                )
                            }
                            Err(e) => {
                                fallos.push(format!("Revisión visual, intento {intento}: {e}"));
                                if e.kind() == ErrorKind::NotConnected {
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => fallos.push(limpiar_lineas(&format!(
                        "Juez local, intento {intento}: {e}"
                    ))),
                }
            }
        }
        if intentos == 0 {
            fallos.push("Tutor local deshabilitado o sin configurar".into());
        }

        let Some(nube) = self.nube else {
            return Err(Error::new(
                ErrorKind::NotConnected,
                format!(
                    "{}\nNube inactiva. Revisa DOTO_NUBE y la configuración del proveedor.",
                    fallos.join("\n")
                ),
            ));
        };
        self.estadisticas.escaladas += 1;
        // El historial de la nube excluye los fallos de bloques privados de memoria.
        let historial: Vec<_> = fallos[inicio_local..]
            .iter()
            .map(|e| diagnostico_nube(e))
            .collect();
        let consulta = consultar_texto(
            &limpiar_lineas(etiquetas),
            &limpiar_lineas(objetivo),
            imagen.is_some(),
            &historial,
            "",
        );
        let mut peinado = String::new();
        let resultado = nube
            .consultar(&consulta, imagen.as_deref())
            .and_then(|nueva| {
                if let Some(bloque) = peinado_diagnostico(&nueva) {
                    peinado = format!("Peinado propuesto | {bloque}\n");
                }
                self.comprobar(cerebro, objetivo, nueva)
            });
        match resultado {
            Ok((propuesta, archivos)) => {
                let observaciones_visuales = self
                    .revisar(
                        Nivel::Nube,
                        objetivo,
                        &propuesta,
                        &archivos,
                        imagen.as_deref(),
                    )
                    .map_err(|e| {
                        Error::new(e.kind(), format!("{peinado}Nivel 3, revisión visual: {e}"))
                    })?;
                absorber(
                    cerebro,
                    etiquetas,
                    meta,
                    Resolucion {
                        nivel: Nivel::Nube,
                        id: 0,
                        propuesta,
                        intentos_locales: intentos,
                        archivos,
                        observaciones_visuales,
                    },
                )
            }
            Err(e) => Err(Error::new(
                e.kind(),
                format!(
                    "{}\n{peinado}Nivel 3: {}",
                    fallos.join("\n"),
                    diagnostico_nube(&e.to_string())
                ),
            )),
        }
    }

    fn revisar(
        &mut self,
        nivel: Nivel,
        objetivo: &str,
        propuesta: &RespuestaMaestro,
        archivos: &[PathBuf],
        referencia: Option<&str>,
    ) -> io::Result<Option<String>> {
        let nube = self
            .revisor_nube
            .filter(|_| referencia.is_some() && nivel == Nivel::Nube);
        let renders: Vec<_> = std::iter::once("preview.png")
            .chain(juez::VISTAS)
            .filter_map(|nombre| buscar_archivo(archivos, nombre).map(|p| (nombre, p)))
            .collect();
        if renders.is_empty() {
            return Ok(None);
        }
        let Some(revisor) = self.revisor_local.or(nube) else {
            if referencia.is_some() && self.revisor_nube.is_some() {
                return Err(Error::new(
                    ErrorKind::NotConnected,
                    "La revisión requiere un revisor local en el nivel 2",
                ));
            }
            return Ok(None);
        };
        let mut nombres = Vec::new();
        let mut imagenes = Vec::new();
        let mut total = referencia.map_or(0, str::len);
        if referencia.is_some() {
            nombres.push("referencia original");
        }
        for (nombre, ruta) in renders {
            let datos = leer_png(ruta).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidData,
                    format!("No se pudo validar el render {nombre}"),
                )
            })?;
            total += datos.len().div_ceil(3) * 4;
            if total > LIMITE_IMAGENES {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    "Imágenes de revisión demasiado grandes",
                ));
            }
            imagenes.push(base64(&datos));
            nombres.push(nombre);
        }
        let imagenes: Vec<_> = referencia
            .into_iter()
            .chain(imagenes.iter().map(String::as_str))
            .collect();
        let mut texto = format!(
            "Evalúa si el resultado cumple el objetivo. Comprueba la silueta, la visibilidad de los ojos, \
             el peinado y la ropa en todas las vistas disponibles. Si lo rechazas indica una corrección concreta.\n\
             Objetivo: {}\nPropuesta validada: {}\nOrden de los PNG: {}.",
            limpiar_lineas(objetivo), limpiar_lineas(&serde_json::to_string(propuesta)?), nombres.join(", ")
        );
        if let Some(ruta) = buscar_archivo(archivos, "auditoria.json") {
            let resumen = resumen_auditoria(ruta).map_err(|_| {
                Error::new(
                    ErrorKind::InvalidData,
                    "No se pudo validar el resumen de auditoría",
                )
            })?;
            texto.push_str(&format!("\nAuditoría: {resumen}"));
        }
        let mut veredicto = revisor.revisar(&texto, &imagenes);
        // Solo un fallo de transporte permite probar otro revisor. Un veredicto
        // negativo o un contrato inválido nunca se sustituyen por otra opinión.
        if let (Some(_), Some(alternativo), Err(e)) = (self.revisor_local, nube, &veredicto) {
            if fallo_transporte(e.kind()) {
                veredicto = alternativo.revisar(&texto, &imagenes);
            }
        }
        let veredicto = veredicto.map_err(|e| {
            if e.get_ref()
                .is_some_and(|causa| causa.is::<crate::maestros::ErrorHttp>())
            {
                return e;
            }
            if fallo_transporte(e.kind()) {
                Error::new(
                    ErrorKind::NotConnected,
                    "Revisor visual inaccesible. No se guardó la propuesta",
                )
            } else {
                Error::new(
                    ErrorKind::InvalidData,
                    "El revisor no devolvió un veredicto válido",
                )
            }
        })?;
        veredicto.validar()?;
        let observaciones = limpiar_lineas(veredicto.observaciones.trim());
        if !veredicto.aprobado {
            self.estadisticas.revisiones_rechazadas += 1;
            return Err(Error::new(ErrorKind::InvalidData, observaciones));
        }
        self.estadisticas.revisiones_aprobadas += 1;
        Ok(Some(observaciones))
    }

    fn comprobar(
        &self,
        cerebro: &Cerebro,
        objetivo: &str,
        propuesta: RespuestaMaestro,
    ) -> io::Result<(RespuestaMaestro, Vec<PathBuf>)> {
        if longitud(&propuesta) > MAX_PROPUESTA {
            return Err(Error::new(
                ErrorKind::InvalidData,
                "La propuesta supera 8192 bytes",
            ));
        }
        let propuesta = match propuesta {
            RespuestaMaestro::ScriptBpy(s) => RespuestaMaestro::ScriptBpy(preparar_script(&s)?),
            RespuestaMaestro::Receta(orden) => {
                let orden = orden.trim();
                if orden.is_empty() || orden.contains(char::is_control) {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "Se requiere una receta en una línea",
                    ));
                }
                RespuestaMaestro::Receta(orden.to_owned())
            }
        };
        let archivos = self.juez.validar(cerebro, objetivo, &propuesta)?;
        Ok((propuesta, archivos))
    }
}

fn fallo_transporte(tipo: ErrorKind) -> bool {
    matches!(
        tipo,
        ErrorKind::NotConnected
            | ErrorKind::ConnectionRefused
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
            | ErrorKind::TimedOut
            | ErrorKind::HostUnreachable
            | ErrorKind::NetworkUnreachable
            | ErrorKind::BrokenPipe
    )
}

fn buscar_archivo<'a>(archivos: &'a [PathBuf], nombre: &str) -> Option<&'a Path> {
    archivos
        .iter()
        .map(PathBuf::as_path)
        .find(|ruta| ruta.file_name().is_some_and(|s| s == nombre))
}

fn resumen_auditoria(ruta: &Path) -> io::Result<String> {
    let archivo = File::open(ruta)?;
    if archivo.metadata()?.len() > 65536 {
        return Err(ErrorKind::InvalidData.into());
    }
    let doc: serde_json::Value = serde_json::from_reader(archivo.take(65537))?;
    if doc["ok"] == false || doc["stats"]["post_export"] == false {
        return Err(ErrorKind::InvalidData.into());
    }
    resumen_stats(&doc).ok_or_else(|| ErrorKind::InvalidData.into())
}

// Una lista cerrada impide incorporar rutas, registros libres, errores de Blender
// o metadatos de la sesión en el texto que recibe un revisor.
fn resumen_stats(doc: &serde_json::Value) -> Option<String> {
    let stats = doc["stats"].as_object()?;
    let mut limpio = serde_json::Map::new();
    for clave in [
        "hair_objects",
        "hair_vertices",
        "garments",
        "bones",
        "exported_hair_vertices",
        "exported_garments",
        "hair_face_clipping",
        "garment_body_clipping",
        "hair_triangles",
    ] {
        if let Some(valor) = stats.get(clave).and_then(serde_json::Value::as_u64) {
            limpio.insert(clave.to_owned(), valor.into());
        }
    }
    if let Some(valor) = stats
        .get("post_export")
        .and_then(serde_json::Value::as_bool)
    {
        limpio.insert("post_export".into(), valor.into());
    }
    Some(serde_json::Value::Object(limpio).to_string())
}

// En caso de rechazo se puede inspeccionar el peinado sin guardar el recuerdo.
// Nunca se reflejan scripts, etiquetas de piezas ni bloques de texto libre.
fn peinado_diagnostico(propuesta: &RespuestaMaestro) -> Option<&str> {
    let RespuestaMaestro::Receta(orden) = propuesta else {
        return None;
    };
    if orden.len() > MAX_PROPUESTA || orden.chars().any(char::is_control) {
        return None;
    }
    orden.split('|').map(str::trim).find(|bloque| {
        bloque.split_once(':').is_some_and(|(clave, valor)| {
            clave.trim().eq_ignore_ascii_case("peinado") && valor.parse::<crate::Peinado>().is_ok()
        })
    })
}

fn longitud(propuesta: &RespuestaMaestro) -> usize {
    match propuesta {
        RespuestaMaestro::ScriptBpy(s) | RespuestaMaestro::Receta(s) => s.len(),
    }
}

fn consultar_texto(
    etiquetas: &str,
    objetivo: &str,
    visual: bool,
    fallos: &[String],
    anterior: &str,
) -> String {
    let mut texto = format!(
        "Propón una única solución para Doto. {INSTRUCCIONES}\n\
         Para receta usa una orden modular sin el prefijo ensamblar, por ejemplo \
         cuerpo:hombros_anchos@0.25 | expresion:serio | cabello:corto. \
         La receta puede llevar un bloque opcional acabado:anime o una selección \
         como acabado:pesos,normales,outline. \
         Para generar cabello usa peinado:anime o peinado:#RRGGBB,largo_trasero,largo_flequillo \
         (color sRGB hexadecimal, largo trasero 0.12..=1.0 m, flequillo 0.04..=0.25 m). \
         Estilos: peinado:largo, peinado:bob, peinado:corto, peinado:coletas. \
         Tras el estilo puedes añadir un color y luego uno o dos largos, \
         por ejemplo peinado:bob,#2E4A7D,0.21,0.12. \
         peinado: es incompatible con cabello:. En cuerpos VRM sin cabello propio \
         el flujo procedural y la auditoría se activan automáticamente. \
         Usa solo etiquetas de activos indicadas en la tarea. \
         Si la tarea exige una receta, responde con receta.\n\
         Etiquetas: {etiquetas}\nObjetivo: {objetivo}"
    );
    if visual {
        texto.push_str(
            "\nUsa el PNG adjunto como referencia visual para proponer la receta o el ajuste.",
        );
    }
    if !anterior.is_empty() {
        texto.push_str("\nPropuesta anterior para corregir: ");
        texto.push_str(anterior);
    }
    if !fallos.is_empty() {
        texto.push_str("\nHistorial de fallos. Corrige estos errores:\n");
        texto.push_str(&fallos.join("\n"));
    }
    texto
}

/// Diagnóstico publicable. Nunca retransmite el registro completo de Blender.
pub fn diagnostico_nube(error: &str) -> String {
    if error.contains("Blender (") || error.contains("DOTO_AUDIT_JSON:") {
        let mut aviso = "Blender rechazó la propuesta. Registro local omitido.".to_owned();
        if let Some(stats) = error
            .lines()
            .find_map(|s| s.split_once("DOTO_AUDIT_JSON:").map(|(_, v)| v))
            .and_then(|s| serde_json::from_str(s).ok())
            .and_then(|doc| resumen_stats(&doc))
        {
            aviso.push_str(&format!(" Auditoría: {stats}"));
        }
        return aviso;
    }
    limpiar_lineas(error)
}

// Una barra también puede separar proporciones. Solo tratamos el sufijo
// como archivo si tiene extensión y no es el segundo número de una razón.
fn parece_ruta(token: &str) -> bool {
    if token.starts_with('/') || token.contains("//") {
        return true;
    }
    let Some((prefijo, final_)) = token.rsplit_once('/') else {
        return false;
    };
    let nombre = final_.trim_end_matches(['.', ',', ';', '!', '?', ')', ']', '}']);
    if prefijo.parse::<f64>().is_ok() && nombre.parse::<f64>().is_ok() {
        return false;
    }
    nombre
        .rsplit_once('.')
        .is_some_and(|(_, ext)| !ext.is_empty())
}

fn limpiar_lineas(error: &str) -> String {
    let secretos = ["OPENAI_API_KEY", "GEMINI_API_KEY", "DOTO_LOCAL_URL"]
        .into_iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter(|v| !v.is_empty())
        .collect::<Vec<_>>();
    error
        .lines()
        .take(32)
        .map(|linea| {
            let minusculas = linea.to_ascii_lowercase();
            let reservado = [
                "authorization",
                "bearer ",
                "api_key",
                "api-key",
                "apikey",
                "x-goog-",
                "x-api-",
                "api key",
                "set-cookie",
                "proxy-authenticate",
                "www-authenticate",
                "user-agent:",
                "content-type:",
                "host:",
                "cookie:",
                "token=",
                "token:",
                "headers:",
                "aiza",
                "://",
                ":/",
                "\\",
                "../",
                "./",
                "~/",
                "/home/",
                "/tmp/",
                "/users/",
                "localhost:",
                "127.0.0.1:",
            ]
            .iter()
            .any(|s| minusculas.contains(s))
                || minusculas.match_indices("sk-").any(|(i, _)| {
                    minusculas[..i]
                        .chars()
                        .next_back()
                        .is_none_or(|c| !c.is_alphanumeric())
                })
                || secretos.iter().any(|s| linea.contains(s))
                || minusculas.split_whitespace().any(|p| {
                    let p = p.trim_start_matches(['"', '\'', '(', '[', '{']);
                    (p.starts_with("x-") && p.contains(':'))
                        || p.split(['=', ':', '"', '\'', '(', '[', '{', ',', ';', '|'])
                            .any(parece_ruta)
                });
            if reservado || linea.chars().any(char::is_control) {
                "[datos sensibles omitidos]"
            } else {
                linea
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
        .chars()
        .take(4096)
        .collect()
}

fn recuperar(r: &Recuerdo, objetivo: &str) -> Option<(bool, RespuestaMaestro)> {
    match &r.contenido {
        Contenido::ScriptBpy(codigo) => {
            let anotacion = codigo
                .strip_prefix(META)
                .and_then(|texto| texto.split_once('\n'))
                .and_then(|(meta, bloque)| {
                    serde_json::from_str::<String>(meta)
                        .ok()
                        .map(|m| (m, bloque))
                });
            if let Some((guardada, bloque)) = anotacion {
                (guardada == objetivo)
                    .then(|| (true, RespuestaMaestro::ScriptBpy(bloque.to_owned())))
            } else {
                // Los scripts de confianza de v0.4 no llevan un objetivo adjunto.
                Some((false, RespuestaMaestro::ScriptBpy(codigo.clone())))
            }
        }
        Contenido::Receta {
            objetivo: guardado,
            orden,
        } if guardado == objetivo => Some((true, RespuestaMaestro::Receta(orden.clone()))),
        _ => None,
    }
}

fn absorber(
    cerebro: &mut Cerebro,
    etiquetas: &str,
    objetivo: &str,
    mut solucion: Resolucion,
) -> io::Result<Resolucion> {
    if let (RespuestaMaestro::Receta(orden), Some(glb)) =
        (&solucion.propuesta, solucion.archivos.first())
    {
        if glb.file_name().is_some_and(|s| s == "personaje.glb")
            && glb.parent().and_then(Path::parent) == Some(cerebro.salidas())
        {
            juez::sellar(&solucion.archivos, cerebro.huella_receta(orden)?)?;
        }
    }
    let contenido = match &solucion.propuesta {
        // Una cadena JSON impide que un salto de línea en la meta se ejecute.
        RespuestaMaestro::ScriptBpy(codigo) => Contenido::ScriptBpy(format!(
            "{META}{}\n{codigo}",
            serde_json::to_string(objetivo)?
        )),
        RespuestaMaestro::Receta(orden) => Contenido::Receta {
            objetivo: objetivo.to_owned(),
            orden: orden.clone(),
        },
    };
    solucion.id = cerebro.absorber_validada(etiquetas, contenido)?;
    Ok(solucion)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memoria::Memoria;
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Sesion(PathBuf);

    impl Sesion {
        fn nueva() -> io::Result<Self> {
            static CONTADOR: AtomicUsize = AtomicUsize::new(0);
            let numero = CONTADOR.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!("doto05-{}-{numero}", std::process::id()));
            fs::create_dir(&dir)?;
            Ok(Self(dir))
        }

        fn archivo(&self) -> PathBuf {
            self.0.join("doto.mem")
        }

        fn abrir(&self) -> io::Result<Cerebro> {
            Cerebro::con_rutas(
                self.0.join("base.obj"),
                self.0.join("salidas"),
                self.archivo(),
            )
        }

        fn sembrar(&self, exito: bool) -> io::Result<Cerebro> {
            let mut m = Memoria::default();
            let id = m.aprender("altura", Contenido::ScriptBpy("bloque manual".into()))?;
            m.evaluar(&[id], exito)?;
            m.guardar(self.archivo())?;
            self.abrir()
        }
    }

    impl Drop for Sesion {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Default)]
    struct MaestroMock {
        respuestas: RefCell<VecDeque<io::Result<RespuestaMaestro>>>,
        consultas: RefCell<Vec<String>>,
        imagenes: RefCell<Vec<Option<String>>>,
    }

    impl MaestroMock {
        fn con(respuestas: Vec<io::Result<RespuestaMaestro>>) -> Self {
            Self {
                respuestas: RefCell::new(respuestas.into()),
                ..Self::default()
            }
        }

        fn cantidad(&self) -> usize {
            self.consultas.borrow().len()
        }
    }

    impl Maestro for MaestroMock {
        fn consultar(&self, texto: &str, imagen: Option<&str>) -> io::Result<RespuestaMaestro> {
            self.imagenes.borrow_mut().push(imagen.map(str::to_owned));
            self.consultas.borrow_mut().push(texto.to_owned());
            self.respuestas
                .borrow_mut()
                .pop_front()
                .expect("Llamada de IA no prevista")
        }
    }

    #[derive(Default)]
    struct JuezMock {
        errores: RefCell<VecDeque<&'static str>>,
        vistos: RefCell<Vec<RespuestaMaestro>>,
    }

    impl JuezMock {
        fn fallar(mensajes: &[&'static str]) -> Self {
            Self {
                errores: RefCell::new(mensajes.iter().copied().collect()),
                ..Self::default()
            }
        }
    }

    impl JuezValidacion for JuezMock {
        fn validar(
            &self,
            _: &Cerebro,
            _: &str,
            propuesta: &RespuestaMaestro,
        ) -> io::Result<Vec<PathBuf>> {
            self.vistos.borrow_mut().push(propuesta.clone());
            match self.errores.borrow_mut().pop_front() {
                Some(mensaje) => Err(Error::other(mensaje)),
                None => Ok(Vec::new()),
            }
        }
    }

    fn script(factor: f32) -> io::Result<RespuestaMaestro> {
        Ok(RespuestaMaestro::ScriptBpy(format!("altura({factor})")))
    }

    struct JuezConVistas {
        archivos: Vec<PathBuf>,
        llamadas: std::cell::Cell<usize>,
    }

    impl JuezConVistas {
        fn nuevo(dir: &Sesion) -> io::Result<Self> {
            let mut archivos = Vec::new();
            // Cada vista contiene un bloque distinto con CRC válido. La lista va
            // invertida para comprobar que el protocolo impone su propio orden.
            for nombre in std::iter::once("preview.png").chain(juez::VISTAS) {
                let bloque = format!("tEXtNombre\0{nombre}");
                let mut datos = ((bloque.len() - 4) as u32).to_be_bytes().to_vec();
                datos.extend(bloque.as_bytes());
                datos.extend(crc_png(bloque.as_bytes()));
                let mut imagen = PNG.to_vec();
                imagen.splice(33..33, datos);
                let ruta = dir.0.join(nombre);
                fs::write(&ruta, imagen)?;
                archivos.push(ruta);
            }
            let audit = dir.0.join("auditoria.json");
            fs::write(
                &audit,
                r#"{"ok":true,"stats":{"hair_vertices":123,"post_export":true,"archivo":"C:\\Users\\privado","bones":"sk-falso"},"errors":[]}"#,
            )?;
            archivos.push(audit);
            archivos.reverse();
            Ok(Self {
                archivos,
                llamadas: std::cell::Cell::new(0),
            })
        }
    }

    impl JuezValidacion for JuezConVistas {
        fn validar(&self, _: &Cerebro, _: &str, _: &RespuestaMaestro) -> io::Result<Vec<PathBuf>> {
            self.llamadas.set(self.llamadas.get() + 1);
            Ok(self.archivos.clone())
        }
    }

    #[derive(Default)]
    struct RevisorMock {
        respuestas: RefCell<VecDeque<io::Result<crate::VeredictoVisual>>>,
        solicitudes: RefCell<Vec<(String, Vec<String>)>>,
    }

    impl RevisorMock {
        fn con(respuestas: &[(bool, &str)]) -> Self {
            let revisor = Self::default();
            for &(aprobado, observaciones) in respuestas {
                revisor
                    .respuestas
                    .borrow_mut()
                    .push_back(Ok(crate::VeredictoVisual {
                        aprobado,
                        observaciones: observaciones.into(),
                    }));
            }
            revisor
        }
    }

    impl RevisorVisual for RevisorMock {
        fn revisar(&self, texto: &str, imagenes: &[&str]) -> io::Result<crate::VeredictoVisual> {
            self.solicitudes.borrow_mut().push((
                texto.to_owned(),
                imagenes.iter().map(|s| s.to_string()).collect(),
            ));
            self.respuestas
                .borrow_mut()
                .pop_front()
                .expect("Revisión no prevista")
        }
    }

    fn receta(color: &str) -> io::Result<RespuestaMaestro> {
        Ok(RespuestaMaestro::Receta(format!(
            "cuerpo_base:vroid | peinado:#{color},0.32,0.13"
        )))
    }

    #[test]
    fn diagnostico_de_blender_solo_incluye_metricas_permitidas() {
        let texto = concat!(
            "Juez local, intento 1: Blender (exit 1)\n",
            "x-goog-api-key: privado\nhttps://ejemplo.privado/usuario\n",
            r#"DOTO_AUDIT_JSON:{"ok":false,"errors":["/home/privado"],"stats":{"hair_vertices":42,"bones":"privado","key":"privado","post_export":false}}"#
        );
        let mensaje = diagnostico_nube(texto);
        assert!(mensaje.contains("hair_vertices") && mensaje.contains("42"));
        assert!(!mensaje.contains("privado"));
        for linea in [
            "Authorization: Bearer privado",
            "file:///privado",
            "C:\\privado\\obj",
            "ruta='/usr/privado'",
            "X-Maestro: privado",
            "OPENAI_API_KEY=privado",
            "https://privado/",
        ] {
            assert!(!diagnostico_nube(linea).contains("privado"));
        }
    }

    #[test]
    fn solo_devuelve_el_bloque_de_peinado_con_sintaxis_verificada() {
        let orden = RespuestaMaestro::Receta(
            "cuerpo_base:vroid | peinado:bob,#Aa1245,0.20,0.12 | acabado:anime".into(),
        );
        assert_eq!(
            peinado_diagnostico(&orden),
            Some("peinado:bob,#Aa1245,0.20,0.12")
        );
        for texto in [
            "peinado:sk-invalido",
            "peinado:bob,#654321,5",
            "peinado:bob\nruta",
        ] {
            assert!(peinado_diagnostico(&RespuestaMaestro::Receta(texto.into())).is_none());
        }
        assert!(peinado_diagnostico(&RespuestaMaestro::ScriptBpy("peinado:bob".into())).is_none());
    }

    #[test]
    fn rechazo_de_nube_y_render_danado_no_se_absorben() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let ruta = dir.0.join("ref.png");
        fs::write(&ruta, PNG)?;
        let juez = JuezConVistas::nuevo(&dir)?;
        let ia = MaestroMock::con(vec![receta("012345"), receta("012346")]);
        let revisor = RevisorMock::con(&[(false, "La ropa tapa los ojos")]);
        let mut r = Razonador::nuevo(&juez, None, Some(&ia)).con_revisores(None, Some(&revisor));
        let fallo = r
            .razonar_con_imagen(&mut c, "peinado", "violeta", &ruta)
            .unwrap_err();
        assert!(fallo.to_string().contains("ropa tapa los ojos"));
        assert!(fallo.to_string().contains("peinado:#012345,0.32,0.13"));
        assert_eq!(r.estadisticas().revisiones_rechazadas, 1);
        fs::write(dir.0.join("frente.png"), "dañado")?;
        assert!(r
            .razonar_con_imagen(&mut c, "peinado", "violeta", &ruta)
            .is_err());
        assert_eq!(revisor.solicitudes.borrow().len(), 1);
        assert!(c.estado().recuerdos().is_empty() && !dir.archivo().exists());
        Ok(())
    }

    #[test]
    fn distingue_proporciones_de_rutas_y_credenciales() {
        for normal in [
            "proporción cuerpo/rostro.",
            "cambia 0.32/0.13.",
            "mask-based",
            "ajuste mask-based de frente/perfil.",
        ] {
            assert_eq!(limpiar_lineas(normal), normal);
        }
        for privado in [
            "Authorization: Basic secreto",
            "bEaRer secreto",
            "X-Goog-authuser: abc",
            "x-api-key: a",
            "AIzaEjemplo",
            "sk-privado",
            "q=sk-privado",
            "q:sk-privado",
            "'sk-privado'",
            "\"sk-privado\"",
            "https://servidor/a",
            "localhost:8080",
            "127.0.0.1:80",
            r"C:\secreto",
            r"\\servidor\carpeta",
            "C:/secreto",
            "/home/usuario",
            "ruta=/tmp/a",
            "valor:/Users/usuario",
            "../error",
            "./salidas",
            "~/secretos",
            "revisa img/prueba.png.",
            "texturas/iris.obj",
            r#"{"ruta":"dir/vista.png"}"#,
        ] {
            assert_eq!(
                diagnostico_nube(privado),
                "[datos sensibles omitidos]",
                "{privado}"
            );
        }
    }

    #[test]
    fn incluye_estilos_y_solo_metricas_geometricas_permitidas() {
        let prompt = consultar_texto("t", "x", false, &[], "");
        for estilo in ["largo", "bob", "corto", "coletas"] {
            assert!(prompt.contains(&format!("peinado:{estilo}")));
        }
        let stats = serde_json::json!({"hair_face_clipping":2,"garment_body_clipping":3,"hair_triangles":123});
        let mut doc = serde_json::json!({"ok":false,"stats": stats});
        doc["stats"]["origen"] = "/tmp/privado".into();
        assert_eq!(resumen_stats(&doc).unwrap(), stats.to_string());
        let diagnostico = diagnostico_nube(&format!("DOTO_AUDIT_JSON:{doc}"));
        assert!(diagnostico.contains(&stats.to_string()));
        assert!(!diagnostico.contains("privado"));
    }

    #[test]
    fn el_tutor_conoce_la_sintaxis_y_restricciones_de_peinado() {
        let texto = consultar_texto("test", "prueba", false, &[], "");
        for dato in [
            "peinado:anime",
            "peinado:#RRGGBB,largo_trasero,largo_flequillo",
            "sRGB",
            "0.12..=1.0",
            "0.04..=0.25",
            "incompatible con cabello:",
            "VRM",
            "automáticamente",
        ] {
            assert!(texto.contains(dato), "{dato}");
        }
    }

    #[test]
    fn revision_ordena_seis_png_corrige_y_revalida_sin_ia_ni_escrituras() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let ruta = dir.0.join("referencia privada.png");
        fs::write(&ruta, PNG)?;
        let mut c = dir.abrir()?;
        let juez = JuezConVistas::nuevo(&dir)?;
        let tutor = MaestroMock::con(vec![receta("382862"), receta("503C86")]);
        let revisor = RevisorMock::con(&[(false, "Acorta el flequillo"), (true, "Cejas visibles")]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), None).con_revisores(Some(&revisor), None);
        let sol = r.razonar_con_imagen(&mut c, "piloto", "Ajusta el violeta", &ruta)?;
        assert_eq!((sol.nivel, sol.intentos_locales), (Nivel::Local, 2));
        assert_eq!(
            sol.observaciones_visuales.as_deref(),
            Some("Cejas visibles")
        );
        assert!(
            tutor.consultas.borrow()[1].contains("Revisión visual, intento 1: Acorta el flequillo")
        );
        let mut esperadas = vec![PNG_B64.to_owned()];
        for nombre in std::iter::once("preview.png").chain(juez::VISTAS) {
            esperadas.push(base64(&fs::read(dir.0.join(nombre))?));
        }
        for (texto, imagenes) in revisor.solicitudes.borrow().iter() {
            assert_eq!(&esperadas, imagenes);
            assert!(texto.contains("Ajusta el violeta") && texto.contains("peinado:#"));
            assert!(texto.contains("hair_vertices") && texto.contains("123"));
            assert!(!texto.contains("privad") && !texto.contains("sk-falso"));
            assert!(texto.contains("referencia original, preview.png, frente.png, espalda.png, perfil_izquierdo.png, superior_34.png"));
        }
        let antes = fs::read_to_string(dir.archivo())?;
        assert!(!antes.contains("382862") && antes.contains("503C86"));
        assert!(!antes.contains("Cejas visibles") && !antes.contains(PNG_B64));
        let fecha = fs::metadata(dir.archivo())?.modified()?;
        let mut reabierto = dir.abrir()?;
        let b = r.razonar_con_imagen(&mut reabierto, "piloto", "Ajusta el violeta", &ruta)?;
        assert_eq!(
            (b.nivel, b.id, b.observaciones_visuales),
            (Nivel::Memoria, sol.id, None)
        );
        assert_eq!(fecha, fs::metadata(dir.archivo())?.modified()?);
        assert_eq!(antes, fs::read_to_string(dir.archivo())?);
        assert_eq!(
            (
                juez.llamadas.get(),
                tutor.cantidad(),
                revisor.solicitudes.borrow().len()
            ),
            (3, 2, 2)
        );
        let s = r.estadisticas();
        assert_eq!(
            (s.revisiones_aprobadas, s.revisiones_rechazadas, s.memoria),
            (1, 1, 1)
        );
        Ok(())
    }

    #[test]
    fn rechazo_visual_escala_con_historial_limpio_y_prefiere_revisor_local() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let ruta = dir.0.join("ref.png");
        fs::write(&ruta, PNG)?;
        let juez = JuezConVistas::nuevo(&dir)?;
        let tutor = MaestroMock::con(vec![receta("111111"), receta("222222")]);
        let nube = MaestroMock::con(vec![receta("333333")]);
        let local = RevisorMock::con(&[
            (
                false,
                "Falta volumen\nC:\\Users\\privado\\malla.obj\nAuthorization: Bearer xyz",
            ),
            (
                false,
                "Corrige la nuca\nhttps://privado.local\n/tmp/secreto\nx-goog-api-key: clave",
            ),
            (true, "Bien"),
        ]);
        let remoto = RevisorMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube))
            .con_revisores(Some(&local), Some(&remoto));
        r.max_intentos_local = 2;
        let sol = r.razonar_con_imagen(&mut c, "pelo", "revisar", &ruta)?;
        assert_eq!(sol.nivel, Nivel::Nube);
        let q = &nube.consultas.borrow()[0];
        assert!(q.contains("Falta volumen") && q.contains("Corrige la nuca"));
        for privado in [
            "privado",
            "xyz",
            "clave",
            "secreto",
            "Authorization",
            "api-key",
            "111111",
            "222222",
        ] {
            assert!(!q.contains(privado), "{privado}");
        }
        assert_eq!(local.solicitudes.borrow().len(), 3);
        assert!(remoto.solicitudes.borrow().is_empty());
        assert_eq!(r.estadisticas().revisiones_rechazadas, 2);
        assert_eq!(c.estado().recuerdos().len(), 1);
        Ok(())
    }

    #[test]
    fn la_autorizacion_de_png_en_nube_se_limita_a_una_consulta() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let ruta = dir.0.join("ref.png");
        fs::write(&ruta, PNG)?;
        let mut c = dir.abrir()?;
        let juez = JuezConVistas::nuevo(&dir)?;
        let nube = MaestroMock::con(vec![receta("345678"), receta("123456")]);
        let remoto = RevisorMock::con(&[(true, "OK")]);
        let mut r = Razonador::nuevo(&juez, None, Some(&nube)).con_revisores(None, Some(&remoto));
        r.razonar_con_imagen(&mut c, "pelo", "cambiar", &ruta)?;
        let sol = r.razonar(&mut c, "pelo", "cambiar")?;
        assert_eq!(sol.observaciones_visuales, None);
        assert_eq!(remoto.solicitudes.borrow().len(), 1);
        assert_eq!(remoto.solicitudes.borrow()[0].1.len(), 6);
        assert!(nube.imagenes.borrow()[1].is_none());
        Ok(())
    }

    #[test]
    fn revisor_caido_y_rechazo_final_no_contaminan_memoria() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.sembrar(true)?;
        let antes = fs::read(dir.archivo())?;
        let juez = JuezConVistas::nuevo(&dir)?;
        let tutor = MaestroMock::con(vec![receta("112233")]);
        let nube = MaestroMock::con(vec![receta("335577")]);
        let local = RevisorMock::con(&[(false, "Falta flequillo")]);
        local.respuestas.borrow_mut().push_front(Err(Error::new(
            ErrorKind::ConnectionRefused,
            "Authorization: secret https://private",
        )));
        let remoto = RevisorMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube))
            .con_revisores(Some(&local), Some(&remoto));
        let error = r
            .razonar(&mut c, "pelo", "cambiar")
            .unwrap_err()
            .to_string();
        assert!(error.contains("Falta flequillo"));
        assert!(!error.contains("secret"));
        assert!(nube.consultas.borrow()[0].contains("inaccesible"));
        assert!(!nube.consultas.borrow()[0].contains("private"));
        assert_eq!(fs::read(dir.archivo())?, antes);
        assert_eq!(c.estado().recuerdos().len(), 1);
        assert!(remoto.solicitudes.borrow().is_empty());
        Ok(())
    }

    const PNG: &[u8] = &[
        137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 4,
        0, 0, 0, 181, 28, 12, 2, 0, 0, 0, 11, 73, 68, 65, 84, 120, 218, 99, 100, 248, 15, 0, 1, 5,
        1, 1, 39, 24, 227, 102, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
    ];
    const PNG_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

    #[test]
    fn base64_rfc4648_y_png() {
        for (bytes, esperado) in [
            (&b""[..], ""),
            (b"f", "Zg=="),
            (b"fo", "Zm8="),
            (b"foo", "Zm9v"),
            (b"foob", "Zm9vYg=="),
            (b"fooba", "Zm9vYmE="),
            (b"foobar", "Zm9vYmFy"),
            (&[251, 255, 255], "+///"),
            (PNG, PNG_B64),
        ] {
            assert_eq!(base64(bytes), esperado);
        }
        assert_eq!(MAX_PNG, 6 * 1024 * 1024);
        assert_eq!(base64(&vec![0; MAX_PNG as usize]).len(), 8 * 1024 * 1024);
    }

    #[test]
    fn rechaza_png_ausente_truncado_corrupto_y_demasiado_grande_antes_de_consultar(
    ) -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let ruta = dir.0.join("invalido.png");
        let mut c = dir.abrir()?;
        let ia = MaestroMock::default();
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&ia), Some(&ia));
        assert!(r.razonar_con_imagen(&mut c, "x", "prueba", &ruta).is_err());
        let mut corrupto = PNG.to_vec();
        corrupto[48] ^= 1;
        for datos in [&b"texto"[..], &PNG[..8], &PNG[..PNG.len() - 1], &corrupto] {
            fs::write(&ruta, datos)?;
            assert_eq!(
                r.razonar_con_imagen(&mut c, "x", "prueba", &ruta)
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidData
            );
        }
        fs::write(&ruta, PNG)?;
        File::options()
            .write(true)
            .open(&ruta)?
            .set_len(MAX_PNG + 1)?;
        let e = r
            .razonar_con_imagen(&mut c, "x", "prueba", &ruta)
            .unwrap_err();
        assert!(e.to_string().contains("8 MiB"));
        assert_eq!(ia.cantidad(), 0);
        assert!(!dir.archivo().exists());
        Ok(())
    }

    #[test]
    fn referencia_visual_llega_a_cada_intento_y_nube_y_se_reutiliza_tras_reabrir() -> io::Result<()>
    {
        let dir = Sesion::nueva()?;
        let ruta = dir.0.join("referencia privada.png");
        fs::write(&ruta, PNG)?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![script(1.1), script(1.2)]);
        let nube = MaestroMock::con(vec![Ok(RespuestaMaestro::Receta(
            "cabello:corto | acabado:anime".into(),
        ))]);
        let juez = JuezMock::fallar(&["primer fallo", "segundo fallo"]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        r.max_intentos_local = 2;
        let meta = "Aplica el estilo de la referencia";
        let res = r.razonar_con_imagen(&mut c, "trazo", meta, &ruta)?;
        assert_eq!(res.nivel, Nivel::Nube);
        for proveedor in [&tutor, &nube] {
            assert!(proveedor
                .imagenes
                .borrow()
                .iter()
                .all(|s| s.as_deref() == Some(PNG_B64)));
            for solicitud in proveedor.consultas.borrow().iter() {
                assert!(solicitud.contains(meta) && solicitud.contains("acabado:anime"));
                assert!(!solicitud.contains("referencia privada"));
            }
        }
        assert!(nube.consultas.borrow()[0].contains("segundo fallo"));
        let disco = fs::read_to_string(dir.archivo())?;
        assert!(!disco.contains(PNG_B64) && !disco.contains("referencia privada"));
        let mut c = dir.abrir()?;
        let copia = dir.0.join("copia.png");
        fs::copy(&ruta, &copia)?;
        let b = r.razonar_con_imagen(&mut c, "trazo", meta, &copia)?;
        assert_eq!((b.nivel, b.id), (Nivel::Memoria, res.id));
        assert_eq!((tutor.cantidad(), nube.cantidad()), (2, 1));
        Ok(())
    }

    #[test]
    fn texto_y_dos_referencias_con_igual_meta_se_mantienen_separados() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let ruta = dir.0.join("vista.png");
        fs::write(&ruta, PNG)?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![script(1.1), script(1.2), script(1.3)]);
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), None);
        assert_eq!(
            r.razonar_con_imagen(&mut c, "alto", "adaptar", &ruta)?
                .nivel,
            Nivel::Local
        );
        assert_eq!(r.razonar(&mut c, "alto", "adaptar")?.nivel, Nivel::Local);
        let mut otro = PNG.to_vec();
        let mut bloque = b"tEXtAutor\0Doto".to_vec();
        let mut chunk = ((bloque.len() - 4) as u32).to_be_bytes().to_vec();
        bloque.extend_from_slice(&crc_png(&bloque));
        chunk.extend(bloque);
        otro.splice(33..33, chunk);
        fs::write(&ruta, &otro)?;
        assert_eq!(
            r.razonar_con_imagen(&mut c, "alto", "adaptar", &ruta)?
                .nivel,
            Nivel::Local
        );
        assert_eq!(
            r.razonar_con_imagen(&mut c, "alto", "adaptar", &ruta)?
                .nivel,
            Nivel::Memoria
        );
        assert_eq!(r.razonar(&mut c, "alto", "adaptar")?.nivel, Nivel::Memoria);
        assert_eq!(
            &*tutor.imagenes.borrow(),
            &[Some(PNG_B64.to_owned()), None, Some(base64(&otro))]
        );
        Ok(())
    }

    #[test]
    fn nivel_uno_revalida_script_previo_sin_ia_ni_escrituras() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.sembrar(true)?;
        let antes = fs::read(dir.archivo())?;
        let ia = MaestroMock::default();
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&ia), Some(&ia));
        let resultado = r.razonar(&mut c, "ALTURA", "Aumentar altura")?;
        assert_eq!(
            (resultado.nivel, resultado.id, resultado.intentos_locales),
            (Nivel::Memoria, 1, 0)
        );
        assert_eq!(ia.cantidad(), 0);
        assert_eq!(juez.vistos.borrow().len(), 1);
        assert_eq!(r.estadisticas().memoria, 1);
        assert_eq!(fs::read(dir.archivo())?, antes);
        Ok(())
    }

    #[test]
    fn nivel_dos_corrige_fallo_de_memoria_y_del_tutor_y_reutiliza_al_reiniciar() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.sembrar(true)?;
        let tutor = MaestroMock::con(vec![script(1.5), script(1.12)]);
        let nube = MaestroMock::default();
        let juez = JuezMock::fallar(&["Base incompatible #7", "Vértice 382: NaN\nrevisa el eje Z"]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        let meta = "Aumenta la altura un 12 %";
        let a = r.razonar(&mut c, "altura", meta)?;
        assert_eq!((a.nivel, a.id, a.intentos_locales), (Nivel::Local, 2, 2));
        assert!(tutor.consultas.borrow()[0].contains("Base incompatible #7"));
        let solicitudes = tutor.consultas.borrow();
        assert!(solicitudes[1].contains("Vértice 382: NaN\nrevisa el eje Z"));
        assert!(solicitudes[1].contains("altura(1.5)"));
        drop(solicitudes);
        let disco = fs::read_to_string(dir.archivo())?;
        assert!(disco.starts_with("DOTO4\n") && disco.contains("1.12"));
        assert!(!disco.contains("altura(1.5)"));
        let mut reabierto = dir.abrir()?;
        let nuevo = &reabierto.estado().recuerdos()[1];
        assert_eq!((nuevo.exitos, nuevo.exitos_auto), (0, 1));
        let b = r.razonar(&mut reabierto, "altura", meta)?;
        assert_eq!(b.propuesta, a.propuesta);
        assert_eq!((b.nivel, b.id), (Nivel::Memoria, 2));
        assert_eq!((tutor.cantidad(), nube.cantidad()), (2, 0));
        assert_eq!(juez.vistos.borrow().len(), 4);
        assert_eq!((r.estadisticas().memoria, r.estadisticas().local), (1, 1));
        Ok(())
    }

    #[test]
    fn tres_fallos_escalan_con_historial_y_absorben_receta() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![script(0.9), script(1.2), script(1.3)]);
        let orden = "cabello:corto | ojos:aviador";
        let nube = MaestroMock::con(vec![Ok(RespuestaMaestro::Receta(orden.into()))]);
        let juez = JuezMock::fallar(&["error primero", "error segundo", "error tercero"]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        let meta = "Arma un piloto con cabello corto y ojos aviador";
        let sol = r.razonar(&mut c, "piloto", meta)?;
        assert_eq!((sol.nivel, sol.intentos_locales), (Nivel::Nube, 3));
        let solicitudes = nube.consultas.borrow();
        for dato in [meta, "error primero", "error segundo", "error tercero"] {
            assert!(solicitudes[0].contains(dato));
        }
        assert!(!solicitudes[0].contains("altura(1.3)"));
        drop(solicitudes);
        let mut c = dir.abrir()?;
        assert!(
            matches!(&c.estado().recuerdos()[0].contenido, Contenido::Receta{orden:o,..} if o==orden)
        );
        assert!(c.crear("piloto").is_err());
        assert_eq!(r.razonar(&mut c, "piloto", meta)?.nivel, Nivel::Memoria);
        assert_eq!((tutor.cantidad(), nube.cantidad()), (3, 1));
        assert_eq!((r.estadisticas().escaladas, r.estadisticas().nube), (1, 1));
        Ok(())
    }

    #[test]
    fn rechazo_total_no_modifica_un_byte_ni_crea_recuerdos() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.sembrar(false)?;
        let antes = fs::read(dir.archivo())?;
        let tutor = MaestroMock::con(vec![script(1.1), script(1.2)]);
        let nube = MaestroMock::con(vec![script(1.3)]);
        let juez = JuezMock::fallar(&["A", "B", "C"]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        r.max_intentos_local = 2;
        let e = r.razonar(&mut c, "altura", "estirar").unwrap_err();
        assert!(e.to_string().contains("Nivel 3: C"));
        assert_eq!(juez.vistos.borrow().len(), 3);
        assert_eq!(c.estado().recuerdos().len(), 1);
        assert_eq!(fs::read(dir.archivo())?, antes);
        assert_eq!(
            r.estadisticas(),
            Estadisticas {
                escaladas: 1,
                fallidas: 1,
                ..Estadisticas::default()
            }
        );
        Ok(())
    }

    #[test]
    fn tutor_apagado_escala_de_inmediato_y_rechaza_codigo_ajeno() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![Err(Error::new(
            ErrorKind::ConnectionRefused,
            "llama.cpp apagado",
        ))]);
        let nube = MaestroMock::con(vec![Ok(RespuestaMaestro::ScriptBpy("import os".into()))]);
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        assert!(r.razonar(&mut c, "ojos", "azules").is_err());
        assert!(nube.consultas.borrow()[0].contains("llama.cpp apagado"));
        assert_eq!(tutor.cantidad(), 1);
        assert!(juez.vistos.borrow().is_empty());
        assert!(!dir.archivo().exists());
        Ok(())
    }

    #[test]
    fn no_confunde_objetivos_ni_etiquetas_parciales() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![script(1.1), script(1.2), script(1.3)]);
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), None);
        let meta = "Altura\nimport os";
        r.razonar(&mut c, "alto", meta)?;
        r.razonar(&mut c, "alto", "subir un 20 %")?;
        r.razonar(&mut c, "alto,fuerte", meta)?;
        assert_eq!(tutor.cantidad(), 3);
        assert_eq!(dir.abrir()?.estado().recuerdos().len(), 3);
        assert!(!fs::read_to_string(dir.archivo())?.contains("\nimport os"));
        assert!(r.razonar(&mut c, "alto,", "subir").is_err());
        assert_eq!(tutor.cantidad(), 3);
        Ok(())
    }

    #[test]
    fn la_nube_solo_recibe_diagnosticos_del_tutor_sin_logs_privados() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.sembrar(true)?;
        let tutor = MaestroMock::con(vec![script(1.01), script(1.02), script(1.03)]);
        let nube = MaestroMock::con(vec![script(1.1)]);
        let juez = JuezMock::fallar(&[
            "mensaje del script privado",
            "Blender (exit code: 1):\nsalida privada",
            "archivo C:\\Users\\usuario\\prueba.obj",
            "relación alto/ancho incorrecta",
        ]);
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        let resultado = r.razonar(&mut c, "altura", "más altura")?;
        assert_eq!(resultado.nivel, Nivel::Nube);
        assert!(tutor.consultas.borrow()[1].contains("Blender (exit code: 1):\nsalida privada"));
        let consultas = nube.consultas.borrow();
        let solicitud = &consultas[0];
        assert!(!solicitud.contains("privad"));
        assert!(!solicitud.contains("usuario"));
        assert!(solicitud.contains("relación alto/ancho incorrecta"));
        Ok(())
    }

    #[test]
    fn json_invalido_se_corrige_localmente_antes_de_ir_a_la_nube() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        let tutor = MaestroMock::con(vec![
            Err(Error::new(ErrorKind::InvalidData, "JSON truncado")),
            script(1.1),
        ]);
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), None);
        assert_eq!(r.razonar(&mut c, "altura", "subir")?.intentos_locales, 2);
        assert!(tutor.consultas.borrow()[1].contains("JSON truncado"));
        assert_eq!(juez.vistos.borrow().len(), 1);
        assert_eq!(r.estadisticas().escaladas, 0);
        Ok(())
    }

    #[test]
    fn comentarios_de_doto4_y_nuevas_recetas_conviven() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut m = Memoria::default();
        let comentario = "# doto.receta.v1 nota anterior";
        m.aprender("nota", Contenido::ScriptBpy(comentario.into()))?;
        m.aprender(
            "piloto",
            Contenido::Receta {
                objetivo: "probar\nuna receta".into(),
                orden: "ojos:verdes".into(),
            },
        )?;
        m.guardar(dir.archivo())?;
        let c = dir.abrir()?;
        assert_eq!(m.recuerdos(), c.estado().recuerdos());
        assert!(c.crear_script(0).is_err());
        assert!(c.crear_script(2).is_err());
        assert!(c.crear_script(999).is_err());
        Ok(())
    }

    #[test]
    fn error_de_persistencia_no_dispara_nube_ni_deja_cambios_en_ram() -> io::Result<()> {
        let dir = Sesion::nueva()?;
        let mut c = dir.abrir()?;
        fs::create_dir(dir.archivo())?;
        let tutor = MaestroMock::con(vec![script(1.1)]);
        let nube = MaestroMock::default();
        let juez = JuezMock::default();
        let mut r = Razonador::nuevo(&juez, Some(&tutor), Some(&nube));
        assert!(r.razonar(&mut c, "alto", "subir").is_err());
        assert_eq!(nube.cantidad(), 0);
        assert!(c.estado().recuerdos().is_empty());
        Ok(())
    }
}

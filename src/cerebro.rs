use crate::juez;
use crate::juez::ResultadoEnsamblaje;
use crate::malla::{aplicar_deltas, calcular_delta, evaluar_canon_realista, Anatomia, Malla};
use crate::memoria::{Contenido, Memoria, ReferenciaDelta};
use crate::personaje::{self, Acabado, CategoriaPieza, Orden, RecetaPersonaje};
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{self, Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{fs, io};

/// Resultado ya validado. Los IDs identifican exactamente los bloques ejecutados.
#[derive(Debug)]
pub struct Creacion {
    pub ids: Vec<u32>,
    pub omitidas: Vec<String>,
    pub modelo: PathBuf,
    pub preview: PathBuf,
    pub anatomia: Anatomia,
}

#[derive(Debug, Default)]
pub struct ResumenIngesta {
    pub deltas: usize,
    pub perfiles: usize,
    pub errores: usize,
    pub nuevos: usize,
    pub detalles: Vec<String>,
}

impl ResumenIngesta {
    fn error(&mut self, ruta: &Path, e: io::Error) {
        self.errores += 1;
        self.detalles.push(format!("{}: {e}", ruta.display()));
    }
}

/// Cada par representa un ID de delta y su intensidad.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidato {
    pub iteracion: usize,
    pub mezcla: Vec<(u32, f32)>,
    pub puntaje: f32,
}

#[derive(Debug)]
pub struct LoteCuracion {
    pub lote_id: u64,
    pub carpeta: PathBuf,
    pub cuadricula: PathBuf,
    pub modelos: Vec<PathBuf>,
    pub candidatos: Vec<Candidato>,
    pub hilos: usize,
    pub exitos_auto: usize,
    pub fallos_auto: usize,
    pub tiempo_ram: Duration,
    pub tiempo_total: Duration,
}

pub const MAX_CANDIDATOS: usize = 16;
pub const UMBRAL_CANON: f32 = 0.70;

type Renderizador = fn(&[PathBuf], &Path) -> io::Result<()>;
type Ensamblador = fn(
    &Malla,
    &[(CategoriaPieza, PathBuf)],
    &Path,
    Option<&Malla>,
    Acabado,
    Option<personaje::Peinado>,
) -> io::Result<ResultadoEnsamblaje>;

fn entrada(mensaje: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, mensaje)
}

fn es_obj(ruta: &Path) -> bool {
    ruta.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("obj"))
}

struct Maestro {
    malla: Malla,
    firma: u64,
    glb: Option<PathBuf>,
}

impl Maestro {
    fn obj(malla: Malla) -> Self {
        Self {
            firma: malla.firma_base(),
            malla,
            glb: None,
        }
    }
}

pub(crate) fn comprobar_etiquetas(etiquetas: &str) -> io::Result<()> {
    if etiquetas
        .split(',')
        .any(|e| e.trim().is_empty() || e.contains(char::is_control))
    {
        return Err(entrada("Cada etiqueta debe contener texto visible"));
    }
    Ok(())
}

/// Punto de entrada compartido por la terminal, una GUI o un motor de juego.
pub struct Cerebro {
    base: PathBuf,
    salidas: PathBuf,
    archivo: PathBuf,
    memoria: Memoria,
    renderizar: Renderizador,
    ensamblador: Ensamblador,
}

impl Cerebro {
    pub fn nuevo(base: impl AsRef<Path>) -> io::Result<Self> {
        Self::con_rutas(base, "salidas", "doto.mem")
    }

    pub fn con_rutas(
        base: impl AsRef<Path>,
        salidas: impl AsRef<Path>,
        archivo: impl AsRef<Path>,
    ) -> io::Result<Self> {
        let archivo = path::absolute(archivo)?;
        Ok(Self {
            base: path::absolute(base)?,
            salidas: path::absolute(salidas)?,
            memoria: Memoria::cargar(&archivo)?,
            renderizar: juez::renderizar_cuadricula,
            ensamblador: juez::ensamblar_ajustado,
            archivo,
        })
    }

    pub fn base(&self) -> &Path {
        &self.base
    }

    pub(crate) fn salidas(&self) -> &Path {
        &self.salidas
    }

    /// Resuelve nuevamente las etiquetas y verifica las copias y deltas en disco.
    /// El sello depende del contenido y de los pesos, nunca de la ruta local.
    pub(crate) fn huella_receta(&self, orden: &str) -> io::Result<u64> {
        let receta = self.resolver_receta(orden)?;
        let mut h = crate::Huella::nueva();
        h.campo(orden.as_bytes());
        h.bytes(&receta.firma_base.to_le_bytes());
        h.bytes(&(receta.piezas.len() as u64).to_le_bytes());
        for (&categoria, &id) in &receta.piezas {
            let (_, firma) = personaje::localizar(&self.archivo, &self.memoria, id, categoria)?;
            h.campo(categoria.nombre().as_bytes());
            h.bytes(&id.to_le_bytes());
            h.bytes(&firma.to_le_bytes());
        }
        for (delta, peso) in receta.referencias(&self.memoria)? {
            delta.cargar(&self.archivo)?;
            h.bytes(&delta.huella.to_le_bytes());
            h.bytes(&peso.to_bits().to_le_bytes());
        }
        Ok(h.0)
    }

    pub fn estado(&self) -> &Memoria {
        &self.memoria
    }

    pub fn analizar(&self, ruta: impl AsRef<Path>) -> io::Result<Anatomia> {
        Malla::analizar_archivo(ruta)
    }

    // Si falla la operación o la escritura, la memoria activa no cambia.
    fn transaccion<T>(
        &mut self,
        cambio: impl FnOnce(&mut Memoria) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut propuesta = self.memoria.clone();
        let resultado = cambio(&mut propuesta)?;
        propuesta.guardar(&self.archivo)?;
        self.memoria = propuesta;
        Ok(resultado)
    }

    pub fn fijar_umbral(&mut self, similitud: f32) -> io::Result<()> {
        self.transaccion(|m| m.fijar_umbral(similitud))
    }

    /// Publica la habilidad y su validación automática en una sola transacción.
    pub(crate) fn absorber_validada(
        &mut self,
        etiquetas: &str,
        habilidad: Contenido,
    ) -> io::Result<u32> {
        self.transaccion(|m| {
            let id = m.aprender(etiquetas, habilidad)?;
            m.evaluar_auto(&[id], true)?;
            Ok(id)
        })
    }

    fn proponer_script<T>(
        &mut self,
        ruta: &Path,
        proponer: impl FnOnce(&mut Memoria, String) -> io::Result<T>,
    ) -> io::Result<T> {
        let codigo = fs::read_to_string(ruta)?;
        let base = self.base.clone();
        self.transaccion(|m| {
            // Comprueba etiquetas o ID en la copia antes de ejecutar código de terceros.
            let valor = proponer(m, codigo.clone())?;
            juez::validar_script(base, &codigo)?;
            Ok(valor)
        })
    }

    /// Blender ejecuta el archivo antes de incorporarlo. Usa solo scripts de confianza.
    pub fn aprender_script(&mut self, etiquetas: &str, ruta: impl AsRef<Path>) -> io::Result<u32> {
        self.proponer_script(ruta.as_ref(), |m, codigo| {
            m.aprender(etiquetas, Contenido::ScriptBpy(codigo))
        })
    }

    /// Actualización explícita de un procedimiento, conservando ID y votos.
    pub fn actualizar_script(&mut self, id: u32, ruta: impl AsRef<Path>) -> io::Result<()> {
        self.proponer_script(ruta.as_ref(), |m, codigo| m.actualizar_script(id, codigo))
    }

    pub fn aprender_modelo(&mut self, etiquetas: &str, ruta: impl AsRef<Path>) -> io::Result<u32> {
        let perfil = self.analizar(ruta)?;
        self.transaccion(|m| m.aprender(etiquetas, Contenido::PerfilAnatomico(perfil)))
    }

    /// Copia el activo al lado de la memoria. Nunca conserva la ruta de origen.
    pub fn registrar_pieza(
        &mut self,
        categoria: CategoriaPieza,
        etiquetas: &str,
        ruta: impl AsRef<Path>,
    ) -> io::Result<u32> {
        comprobar_etiquetas(etiquetas)?;
        let pieza = personaje::almacenar(&self.archivo, categoria, ruta.as_ref())?;
        self.transaccion(|m| m.aprender(etiquetas, pieza))
    }

    /// La figura facial debe estar en la misma pose y topología que el maestro.
    pub fn registrar_expresion(
        &mut self,
        etiquetas: &str,
        ruta_obj: impl AsRef<Path>,
    ) -> io::Result<u32> {
        comprobar_etiquetas(etiquetas)?;
        if !es_obj(ruta_obj.as_ref()) {
            return Err(entrada("Se necesita un OBJ de expresión"));
        }
        let base = self.base_obj()?;
        let objetivo = Malla::leer(ruta_obj)?;
        let delta = calcular_delta(&base, &objetivo)?;
        objetivo.analizar_anatomia()?;
        let referencia = ReferenciaDelta::guardar(&self.archivo, base.firma_base(), &delta)?;
        self.transaccion(|m| m.aprender(etiquetas, Contenido::Expresion(referencia)))
    }

    /// Un cuerpo OBJ registrado puede reemplazar a la base activa. Un maestro
    /// GLB conserva su jerarquía en Blender y no participa en los deltas por índice.
    fn maestro(&self, piezas: &BTreeMap<CategoriaPieza, u32>) -> io::Result<Maestro> {
        if let Some(&id) = piezas.get(&CategoriaPieza::CuerpoBase) {
            let (ruta, firma) =
                personaje::localizar(&self.archivo, &self.memoria, id, CategoriaPieza::CuerpoBase)?;
            if !es_obj(&ruta) {
                return Ok(Maestro {
                    malla: Malla::default(),
                    firma,
                    glb: Some(ruta),
                });
            }
            let malla = Malla::leer(ruta)?;
            malla.analizar_anatomia()?;
            return Ok(Maestro::obj(malla));
        }
        Ok(Maestro::obj(self.base_obj()?))
    }

    /// Resuelve una orden sin invocar Blender. Permite editar los pesos en una GUI.
    pub fn resolver_receta(&self, consulta: &str) -> io::Result<RecetaPersonaje> {
        let orden = Orden::leer(consulta, &self.memoria)?;
        let maestro = self.maestro(&orden.piezas)?;
        orden.resolver(&self.memoria, maestro.firma, maestro.malla.vertices.len())
    }

    pub fn ensamblar(&self, consulta: &str) -> io::Result<ResultadoEnsamblaje> {
        self.ensamblar_en(consulta, &self.salidas)
    }

    pub(crate) fn probar_receta(&self, consulta: &str) -> io::Result<()> {
        juez::en_temporal(|dir| self.ensamblar_en(consulta, dir).map(|_| ()))
    }

    fn ensamblar_en(&self, consulta: &str, salida: &Path) -> io::Result<ResultadoEnsamblaje> {
        let orden = Orden::leer(consulta, &self.memoria)?;
        let maestro = self.maestro(&orden.piezas)?;
        let receta = orden.resolver(&self.memoria, maestro.firma, maestro.malla.vertices.len())?;
        self.materializar(&receta, maestro, salida)
    }

    /// Entrada programática para recetas ajustadas en el editor de un cliente.
    pub fn ensamblar_receta(&self, receta: &RecetaPersonaje) -> io::Result<ResultadoEnsamblaje> {
        let maestro = self.maestro(&receta.piezas)?;
        receta.validar_firma(maestro.firma, maestro.malla.vertices.len(), &self.memoria)?;
        self.materializar(receta, maestro, &self.salidas)
    }

    fn materializar(
        &self,
        receta: &RecetaPersonaje,
        maestro: Maestro,
        salida: &Path,
    ) -> io::Result<ResultadoEnsamblaje> {
        let mut piezas = Vec::new();
        if let Some(glb) = maestro.glb {
            piezas.push((CategoriaPieza::CuerpoBase, glb));
        }
        for (&categoria, &id) in &receta.piezas {
            if categoria != CategoriaPieza::CuerpoBase {
                let (ruta, _) = personaje::localizar(&self.archivo, &self.memoria, id, categoria)?;
                piezas.push((categoria, ruta));
            }
        }

        let referencias = receta.referencias(&self.memoria)?;
        let deformado;
        let (cuerpo, reposo) = if referencias.is_empty() {
            (&maestro.malla, None)
        } else {
            let datos = referencias
                .iter()
                .map(|(d, peso)| Ok((d.cargar(&self.archivo)?, *peso)))
                .collect::<io::Result<Vec<_>>>()?;
            let deltas = datos
                .iter()
                .map(|(d, peso)| (d.as_slice(), *peso))
                .collect::<Vec<_>>();
            deformado = aplicar_deltas(&maestro.malla, &deltas)?;
            deformado.analizar_anatomia()?;
            (&deformado, Some(&maestro.malla))
        };
        let mut resultado = (self.ensamblador)(
            cuerpo,
            &piezas,
            salida,
            reposo,
            receta.acabado,
            receta.peinado,
        )?;
        resultado.ids = receta.ids();
        Ok(resultado)
    }

    /// Ejecuta exactamente el script validado, incluso si hay varios con las mismas etiquetas.
    pub fn crear_script(&self, id: u32) -> io::Result<Creacion> {
        let bloque = self
            .memoria
            .recuerdo(id)
            .map(|r| &r.contenido)
            .filter(|c| matches!(c, Contenido::ScriptBpy(_)))
            .ok_or_else(|| entrada("El ID debe identificar un script bpy existente"))?;
        let resultado = juez::ejecutar(&self.base, &self.salidas, &[bloque])?;
        Ok(Creacion {
            ids: vec![id],
            omitidas: Vec::new(),
            modelo: resultado.modelo,
            preview: resultado.preview,
            anatomia: resultado.anatomia,
        })
    }

    pub fn crear(&self, etiquetas: &str) -> io::Result<Creacion> {
        let mut seleccion = self.memoria.resolver(etiquetas, |c| {
            !matches!(
                c,
                Contenido::PiezaModular { .. } | Contenido::Expresion(_) | Contenido::Receta { .. }
            )
        });
        let mut original = None;
        if seleccion
            .0
            .iter()
            .any(|r| matches!(r.contenido, Contenido::DeltaMalla(_)))
        {
            if es_obj(&self.base) {
                original = Some(self.base_obj()?);
            }
            // Un delta de otra base no debe ocultar scripts o perfiles compatibles.
            let firma = original.as_ref().map(Malla::firma_base);
            seleccion = self
                .memoria
                .resolver(etiquetas, |contenido| match contenido {
                    Contenido::DeltaMalla(d) => Some(d.base) == firma,
                    Contenido::PiezaModular { .. }
                    | Contenido::Expresion(_)
                    | Contenido::Receta { .. } => false,
                    _ => true,
                });
        }
        let (recuerdos, omitidas) = seleccion;
        if recuerdos.is_empty() {
            return Err(io::Error::other(
                "No hay recuerdos compatibles con esta base y estas etiquetas",
            ));
        }

        // Un delta se refiere a vértices de la base original. Aplicarlos antes de bpy
        // evita depender de que Blender preserve sus índices al importar.
        let mut bloques = Vec::new();
        let mut referencias = Vec::new();
        for r in &recuerdos {
            match &r.contenido {
                Contenido::DeltaMalla(d) => referencias.push(*d),
                otro => bloques.push(otro),
            }
        }
        let resultado = if referencias.is_empty() {
            juez::ejecutar(&self.base, &self.salidas, &bloques)?
        } else {
            let base = original.ok_or_else(|| entrada("Se requiere una base OBJ"))?;
            let datos = referencias
                .iter()
                .map(|d| d.cargar(&self.archivo))
                .collect::<io::Result<Vec<_>>>()?;
            let deltas: Vec<_> = datos.iter().map(|d| (d.as_slice(), 1.0)).collect();
            let malla = aplicar_deltas(&base, &deltas)?;
            juez::ejecutar_sobre_malla(&malla, &self.salidas, &bloques)?
        };
        Ok(Creacion {
            ids: recuerdos.iter().map(|r| r.id).collect(),
            omitidas,
            modelo: resultado.modelo,
            preview: resultado.preview,
            anatomia: resultado.anatomia,
        })
    }

    pub fn evaluar(&mut self, ids: &[u32], exito: bool) -> io::Result<()> {
        self.transaccion(|m| m.evaluar(ids, exito))
    }

    fn base_obj(&self) -> io::Result<Malla> {
        if !es_obj(&self.base) {
            return Err(entrada(
                "Los deltas requieren iniciar Doto con una base .obj",
            ));
        }
        let base = Malla::leer(&self.base)?;
        base.analizar_anatomia()?;
        Ok(base)
    }

    /// Recorre subcarpetas sin seguir enlaces. El orden estable hace reproducibles los IDs.
    pub fn ingerir_carpeta(&mut self, carpeta: impl AsRef<Path>) -> io::Result<ResumenIngesta> {
        let base = self.base_obj()?;
        let firma = base.firma_base();
        let mut resumen = ResumenIngesta::default();
        let raiz = carpeta.as_ref();
        let mut pendientes = vec![raiz.to_path_buf()];
        let mut archivos = Vec::new();
        while let Some(dir) = pendientes.pop() {
            let entradas = match fs::read_dir(&dir) {
                Ok(entradas) => entradas,
                Err(e) if dir != raiz => {
                    resumen.error(&dir, e);
                    continue;
                }
                Err(e) => return Err(e),
            };
            for entrada in entradas {
                match entrada.and_then(|e| Ok((e.path(), e.file_type()?))) {
                    Ok((ruta, tipo)) if tipo.is_dir() => pendientes.push(ruta),
                    Ok((ruta, tipo)) if tipo.is_file() && es_obj(&ruta) => archivos.push(ruta),
                    Ok(_) => continue,
                    Err(e) => resumen.error(&dir, e),
                }
            }
        }
        archivos.sort();
        let mut propuesta = self.memoria.clone();
        for ruta in archivos {
            let mut procesar = || -> io::Result<bool> {
                let nombre = ruta
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| entrada("Nombre OBJ inválido"))?;
                let etiquetas = nombre
                    .split(['_', '-', ',', ' '])
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(",");
                if etiquetas.is_empty() {
                    return Err(entrada("El nombre no proporciona etiquetas"));
                }
                let objetivo = Malla::leer(&ruta)?;
                let anatomia = objetivo.analizar_anatomia()?;
                let compatible = base.misma_topologia(&objetivo);
                let contenido = if compatible {
                    let delta = calcular_delta(&base, &objetivo)?;
                    Contenido::DeltaMalla(ReferenciaDelta::guardar(&self.archivo, firma, &delta)?)
                } else {
                    Contenido::PerfilAnatomico(anatomia)
                };
                propuesta.aprender(&etiquetas, contenido)?;
                Ok(compatible)
            };
            match procesar() {
                Ok(true) => resumen.deltas += 1,
                Ok(false) => resumen.perfiles += 1,
                Err(e) => resumen.error(&ruta, e),
            }
        }
        resumen.nuevos = propuesta.recuerdos().len() - self.memoria.recuerdos().len();
        if propuesta.recuerdos() != self.memoria.recuerdos() {
            propuesta.guardar(&self.archivo)?;
            self.memoria = propuesta;
        }
        Ok(resumen)
    }

    /// Solo se leen deltas al inicio. La simulación no realiza E/S ni crea procesos.
    pub fn entrenar_auto(&mut self, iteraciones: usize, top_n: usize) -> io::Result<LoteCuracion> {
        let inicio = Instant::now();
        if iteraciones == 0 || !(1..=MAX_CANDIDATOS).contains(&top_n) {
            return Err(entrada(
                "Se requiere al menos una iteración y entre 1 y 16 finalistas",
            ));
        }
        let base = self.base_obj()?;
        let motor = Motor::cargar(&base, &self.memoria, &self.archivo)?;
        let hilos = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(iteraciones);
        let t = Instant::now();
        let Parcial { mejores, votos } = motor.simular(iteraciones, top_n, hilos)?;
        let tiempo_ram = t.elapsed();
        if mejores.is_empty() {
            return Err(io::Error::other(
                "Todas las combinaciones produjeron geometría inválida",
            ));
        }

        let lote_id = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos(),
        )
        .map_err(io::Error::other)?;
        let carpeta = self.salidas.join(format!("lote-{lote_id}"));
        let temporal = carpeta.with_extension("tmp");
        fs::create_dir_all(&self.salidas)?;
        fs::create_dir(&temporal)?;
        let publicar = || -> io::Result<()> {
            let mut modelos = Vec::with_capacity(mejores.len());
            let mut manifiesto = fs::File::create(temporal.join("lote.txt"))?;
            writeln!(manifiesto, "DOTOLOTE1 {lote_id} {}", mejores.len())?;
            for (i, candidato) in mejores.iter().enumerate() {
                let ruta = temporal.join(format!("{:02}.obj", i + 1));
                motor.reconstruir(candidato)?.escribir_obj(&ruta)?;
                modelos.push(ruta);
                write!(
                    manifiesto,
                    "{} {} {}",
                    i + 1,
                    candidato.iteracion,
                    candidato.puntaje
                )?;
                for &(id, peso) in &candidato.mezcla {
                    let huella = huella_delta(&self.memoria, id)?;
                    write!(manifiesto, " {id}:{huella}:{peso}")?;
                }
                writeln!(manifiesto)?;
            }
            manifiesto.sync_all()?;
            drop(manifiesto);
            (self.renderizar)(&modelos, &temporal.join("cuadricula.png"))?;
            fs::rename(&temporal, &carpeta)
        };
        if let Err(e) = publicar() {
            let _ = fs::remove_dir_all(&temporal);
            return Err(e);
        }
        drop(motor);

        // Los votos se agregan al final: ningún trabajador modifica la distribución
        // del lote en curso y solo hay una escritura de memoria por entrenamiento.
        let cambios = self.transaccion(|m| {
            for (ids, &[fallos, exitos]) in &votos {
                m.sumar_auto(ids, exitos, fallos)?;
            }
            Ok(())
        });
        if let Err(e) = cambios {
            let _ = fs::remove_dir_all(&carpeta);
            return Err(e);
        }
        let exitos_auto = votos.values().map(|v| v[1]).sum();
        Ok(LoteCuracion {
            lote_id,
            cuadricula: carpeta.join("cuadricula.png"),
            modelos: (1..=mejores.len())
                .map(|i| carpeta.join(format!("{i:02}.obj")))
                .collect(),
            carpeta,
            candidatos: mejores,
            hilos,
            exitos_auto,
            fallos_auto: iteraciones - exitos_auto,
            tiempo_ram,
            tiempo_total: inicio.elapsed(),
        })
    }

    /// Las posiciones se cuentan desde 1. Una selección vacía rechaza el lote entero.
    pub fn curar_lote(&mut self, lote_id: u64, aprobados: &[usize]) -> io::Result<()> {
        if self.memoria.lote_curado(lote_id) {
            return Err(entrada("El lote ya fue curado"));
        }
        let ruta = self
            .salidas
            .join(format!("lote-{lote_id}"))
            .join("lote.txt");
        let registros = leer_lote(&self.memoria, lote_id, &fs::read_to_string(ruta)?)?;
        let mut votos = vec![false; registros.len()];
        for &numero in aprobados {
            if !(1..=votos.len()).contains(&numero) || votos[numero - 1] {
                return Err(entrada("Número de candidato repetido o fuera del lote"));
            }
            votos[numero - 1] = true;
        }
        self.transaccion(|m| {
            for (mezcla, exito) in registros.iter().zip(votos) {
                m.evaluar_mezcla(mezcla, exito)?;
            }
            m.marcar_curado(lote_id)
        })
    }
}

fn huella_delta(m: &Memoria, id: u32) -> io::Result<u64> {
    let i = id.checked_sub(1).ok_or_else(lote_invalido)?;
    match m.recuerdos().get(i as usize).map(|r| &r.contenido) {
        Some(Contenido::DeltaMalla(d)) => Ok(d.huella),
        _ => Err(lote_invalido()),
    }
}

fn lote_invalido() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "El lote está incompleto o no corresponde a la memoria",
    )
}

fn numero<T: std::str::FromStr>(campo: Option<&str>) -> io::Result<T> {
    campo.and_then(|s| s.parse().ok()).ok_or_else(lote_invalido)
}

fn leer_lote(m: &Memoria, lote: u64, texto: &str) -> io::Result<Vec<Vec<(u32, f32)>>> {
    let mut lineas = texto.lines();
    let mut cabecera = lineas.next().ok_or_else(lote_invalido)?.split_whitespace();
    if cabecera.next() != Some("DOTOLOTE1") || numero::<u64>(cabecera.next())? != lote {
        return Err(lote_invalido());
    }
    let n: usize = numero(cabecera.next())?;
    if !(1..=MAX_CANDIDATOS).contains(&n) || cabecera.next().is_some() {
        return Err(lote_invalido());
    }
    let mut registros = Vec::new();
    for i in 1..=n {
        let mut fila = lineas.next().ok_or_else(lote_invalido)?.split_whitespace();
        if numero::<usize>(fila.next())? != i
            || numero::<usize>(fila.next())? == 0
            || !(0.0..=1.0).contains(&numero::<f32>(fila.next())?)
        {
            return Err(lote_invalido());
        }
        let mut mezcla = Vec::new();
        for campo in fila {
            let mut partes = campo.split(':');
            let id = numero(partes.next())?;
            let huella: u64 = numero(partes.next())?;
            let peso: f32 = numero(partes.next())?;
            if huella_delta(m, id)? != huella
                || !(0.15..=1.0).contains(&peso)
                || partes.next().is_some()
            {
                return Err(lote_invalido());
            }
            mezcla.push((id, peso));
        }
        if !(1..=4).contains(&mezcla.len()) || mezcla.windows(2).any(|p| p[0].0 >= p[1].0) {
            return Err(lote_invalido());
        }
        registros.push(mezcla);
    }
    if lineas.next().is_some() {
        return Err(lote_invalido());
    }
    Ok(registros)
}

/// SplitMix64. Cada iteración arranca en su propio estado para que el orden
/// de planificación de los hilos nunca cambie el lote.
struct Azar(u64);

impl Azar {
    fn unidad(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn elegir(&mut self, acumulado: &[f64]) -> usize {
        let ultimo = acumulado.len() - 1;
        let corte = self.unidad() * acumulado[ultimo];
        acumulado.partition_point(|&s| s <= corte).min(ultimo)
    }
}

struct Delta {
    id: u32,
    datos: Vec<[f32; 3]>,
    intensidades: [f64; 8],
}

struct Motor<'a> {
    base: &'a Malla,
    memoria: &'a Memoria,
    semilla: u64,
    deltas: Vec<Delta>,
    acumulado: Vec<f64>,
    grupos: Vec<Vec<usize>>,
    pesos_grupos: Vec<f64>,
}

#[derive(Default, Debug, PartialEq)]
struct Parcial {
    mejores: Vec<Candidato>,
    // Un contador por conjunto, sin conservar mallas ni un historial por iteración.
    votos: BTreeMap<Vec<u32>, [usize; 2]>,
}

impl Parcial {
    fn clasificar(&mut self, candidato: Candidato, limite: usize) {
        let posicion = self.mejores.partition_point(|otro| {
            otro.puntaje > candidato.puntaje
                || (otro.puntaje == candidato.puntaje && otro.iteracion < candidato.iteracion)
        });
        if posicion < limite {
            self.mejores.insert(posicion, candidato);
            self.mejores.truncate(limite);
        }
    }

    fn incorporar(&mut self, otro: Self, limite: usize) {
        for candidato in otro.mejores {
            self.clasificar(candidato, limite);
        }
        for (ids, [fallos, exitos]) in otro.votos {
            let entrada = self.votos.entry(ids).or_default();
            entrada[0] += fallos;
            entrada[1] += exitos;
        }
    }
}

impl<'a> Motor<'a> {
    fn cargar(base: &'a Malla, memoria: &'a Memoria, archivo: &Path) -> io::Result<Self> {
        let firma = base.firma_base();
        let mut deltas = Vec::new();
        let mut acumulado = Vec::new();
        let mut total = 0.0;
        let mut referencias = memoria.deltas(firma);
        referencias.sort_unstable_by_key(|r| r.0);
        for (id, referencia) in referencias {
            if referencia.vertices != base.vertices.len() {
                return Err(entrada("Número de vértices incompatible en un delta"));
            }
            let datos = referencia.cargar(archivo)?;
            // Conservar el recuerdo de una copia de la base, pero no entrenar con él.
            if datos.iter().flatten().all(|&x| x == 0.0) {
                continue;
            }
            // El término constante mantiene una probabilidad de exploración.
            total += (0.1 + f64::from(memoria.peso_delta(id))).powi(2);
            acumulado.push(total);
            let mut suma = 0.0;
            let intensidades = std::array::from_fn(|i| {
                let centro = 0.15 + 0.85 * (i as f32 + 0.5) / 8.0;
                suma += (0.1 + f64::from(memoria.peso_intensidad(id, centro))).powi(2);
                suma
            });
            deltas.push(Delta {
                id,
                datos,
                intensidades,
            });
        }
        if deltas.is_empty() {
            return Err(entrada(
                "Faltan deltas con movimiento. Usa ingerir con variantes de idéntica topología",
            ));
        }
        let mut grupos = Vec::new();
        let mut pesos_grupos = Vec::new();
        let mut suma = 0.0;
        for (s, peso) in memoria.combinaciones_deltas(firma) {
            if peso > 0.5 && s.ids.len() <= 4 {
                let Ok(indices) = s
                    .ids
                    .iter()
                    .map(|id| deltas.binary_search_by_key(id, |d| d.id))
                    .collect::<Result<Vec<_>, _>>()
                else {
                    continue;
                };
                grupos.push(indices);
                suma += f64::from(peso - 0.5);
                pesos_grupos.push(suma);
            }
        }
        Ok(Self {
            base,
            memoria,
            semilla: firma,
            deltas,
            acumulado,
            grupos,
            pesos_grupos,
        })
    }

    fn elegir_indices(&self, azar: &mut Azar) -> Vec<usize> {
        if !self.grupos.is_empty() && azar.unidad() < 0.35 {
            return self.grupos[azar.elegir(&self.pesos_grupos)].clone();
        }
        let cantidad = 1 + (azar.unidad() * self.deltas.len().min(4) as f64) as usize;
        let mut elegidos = Vec::with_capacity(cantidad);
        for intento in 0..3 {
            elegidos.clear();
            while elegidos.len() < cantidad {
                let i = azar.elegir(&self.acumulado);
                if !elegidos.contains(&i) {
                    elegidos.push(i);
                }
            }
            elegidos.sort_unstable();
            if cantidad == 1 || intento == 2 {
                break;
            }
            let ids: Vec<_> = elegidos.iter().map(|&i| self.deltas[i].id).collect();
            if azar.unidad() < 2.0 * f64::from(self.memoria.peso_combinacion(&ids)) {
                break;
            }
        }
        elegidos
    }

    fn simular_hilo(&self, inicio: usize, paso: usize, total: usize, limite: usize) -> Parcial {
        let mut parcial = Parcial::default();
        let mut malla = Malla::default();
        let mut datos = Vec::with_capacity(4);
        for i in (inicio..total).step_by(paso) {
            let mut azar = Azar(self.semilla ^ (i as u64).wrapping_mul(0xd1342543de82ef95));
            let indices = self.elegir_indices(&mut azar);
            datos.clear();
            let mut mezcla = Vec::with_capacity(indices.len());
            for indice in indices {
                let delta = &self.deltas[indice];
                let rango = azar.elegir(&delta.intensidades);
                let peso = (0.15 + 0.85 * (rango as f64 + azar.unidad()) / 8.0) as f32;
                datos.push((delta.datos.as_slice(), peso));
                mezcla.push((delta.id, peso));
            }
            let resultado = malla
                .combinar_vertices(self.base, &datos)
                .and_then(|()| malla.analizar_anatomia());
            let puntaje = resultado.as_ref().map_or(0.0, evaluar_canon_realista);
            let ids = mezcla.iter().map(|&(id, _)| id).collect();
            parcial.votos.entry(ids).or_default()[usize::from(puntaje >= UMBRAL_CANON)] += 1;
            if resultado.is_ok() {
                parcial.clasificar(
                    Candidato {
                        iteracion: i + 1,
                        mezcla,
                        puntaje,
                    },
                    limite,
                );
            }
        }
        parcial
    }

    fn simular(&self, total: usize, limite: usize, hilos: usize) -> io::Result<Parcial> {
        thread::scope(|scope| {
            let mut tareas = Vec::with_capacity(hilos);
            for inicio in 0..hilos {
                tareas.push(thread::Builder::new().spawn_scoped(scope, move || {
                    self.simular_hilo(inicio, hilos, total, limite)
                })?);
            }
            let mut resultado = Parcial::default();
            for tarea in tareas {
                let parcial = tarea
                    .join()
                    .map_err(|_| io::Error::other("Falló un hilo del motor"))?;
                resultado.incorporar(parcial, limite);
            }
            Ok(resultado)
        })
    }

    fn reconstruir(&self, candidato: &Candidato) -> io::Result<Malla> {
        let mut datos = Vec::with_capacity(candidato.mezcla.len());
        for &(id, peso) in &candidato.mezcla {
            let i = self
                .deltas
                .binary_search_by_key(&id, |d| d.id)
                .map_err(|_| entrada("ID de delta inexistente"))?;
            datos.push((self.deltas[i].datos.as_slice(), peso));
        }
        aplicar_deltas(self.base, &datos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_receta_es_independiente_de_la_sesion_y_sensible_al_estilo() -> io::Result<()> {
        let a = Escena::nueva("fnv-a")?;
        let b = Escena::nueva("fnv-b")?;
        let receta = "acabado:anime | peinado:bob";
        let huella = a.abrir()?.huella_receta(receta)?;
        assert_eq!(huella, 0xfdcb178f53078f60);
        assert_eq!(b.abrir()?.huella_receta(receta)?, huella);
        assert_ne!(
            a.abrir()?.huella_receta("acabado:anime | peinado:largo")?,
            huella
        );
        Ok(())
    }

    #[test]
    fn no_publica_cambios_si_falla_el_guardado() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("doto-io-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let mut c = Cerebro::con_rutas("base.obj", &dir, dir.join("ausente/doto.mem"))?;
        let antes = c.estado().umbral();
        assert!(c.fijar_umbral(0.99).is_err());
        assert_eq!(c.estado().umbral(), antes);
        fs::remove_dir(dir)
    }

    #[test]
    fn perfil_persistente_y_rechazo_sin_contaminacion() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!("doto-cerebro-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let archivo = dir.join("doto.mem");
        let obj = dir.join("referencia.obj");
        fs::write(&obj, "v 0 0 -1\nv 0 2 1\nv 0 2 -1\nf 1 2 3\n")?;
        let abrir = || Cerebro::con_rutas(dir.join("ausente.obj"), dir.join("salidas"), &archivo);
        let mut c = abrir()?;
        let id = c.aprender_modelo("atleta", &obj)?;
        c.evaluar(&[id], true)?;
        c.fijar_umbral(0.75)?;
        let datos = fs::read(&archivo)?;
        assert!(datos.starts_with(b"DOTO4\n"));
        assert!(c.aprender_script("invalido", &obj).is_err());
        assert!(c.evaluar(&[0], false).is_err());
        assert!(c.crear("desconocido").is_err());
        assert_eq!(fs::read(&archivo)?, datos);
        let copia = abrir()?;
        assert_eq!(copia.estado().recuerdos(), c.estado().recuerdos());
        assert_eq!(copia.estado().umbral(), 0.75);
        assert_eq!(copia.estado().recuerdos()[0].exitos, 1);
        fs::remove_file(obj)?;
        fs::remove_file(archivo)?;
        fs::remove_dir(dir)
    }

    #[test]
    fn registrar_pieza_copia_verifica_y_no_confunde_categorias() -> io::Result<()> {
        let e = Escena::nueva("piezas")?;
        let mut c = e.abrir()?;
        let ruta = e.0.join("mi cabello.obj");
        fs::copy(&c.base, &ruta)?;
        let id = c.registrar_pieza(CategoriaPieza::Cabello, "corto", &ruta)?;
        assert_eq!(
            id,
            c.registrar_pieza(CategoriaPieza::Cabello, "corto", &ruta)?
        );
        fs::remove_file(&ruta)?;
        let c = e.abrir()?;
        let (copia, _) = personaje::localizar(&c.archivo, c.estado(), id, CategoriaPieza::Cabello)?;
        assert!(copia.starts_with(e.0.join("piezas")));
        assert_eq!(fs::read(&copia)?, fs::read(&c.base)?);
        assert_eq!(
            c.estado()
                .buscar_pieza(CategoriaPieza::Cabello, "corto")
                .unwrap()
                .id,
            id
        );
        assert!(c.crear("corto").is_err());
        fs::write(&copia, "alterada")?;
        let mut c = e.abrir()?;
        c.ensamblador = |_, _, _, _, _, _| panic!("Una pieza alterada no debe llegar a Blender");
        assert!(c.ensamblar("cabello:corto").is_err());
        let roto = e.0.join("invalida.glb");
        fs::write(&roto, b"glTF")?;
        assert!(c
            .registrar_pieza(CategoriaPieza::Ojos, "azules", roto)
            .is_err());
        assert_eq!(c.estado().recuerdos().len(), 1);
        Ok(())
    }

    #[test]
    fn registrar_expresion_requiere_la_topologia_y_separa_el_motor() -> io::Result<()> {
        let e = Escena::nueva("gestos")?;
        let mut c = e.abrir()?;
        assert!(c
            .registrar_expresion("gesto", e.0.join("datos/perfil.obj"))
            .is_err());
        assert!(!c.archivo.exists());
        let mut m = c.base_obj()?;
        m.vertices[15][2] += 0.125;
        let ruta = e.0.join("sonrisa.obj");
        m.escribir_obj(&ruta)?;
        let id = c.registrar_expresion("sonrisa", ruta)?;
        let c = e.abrir()?;
        let base = c.base_obj()?;
        let Contenido::Expresion(d) = c.estado().recuerdos()[0].contenido else {
            panic!("Falta expresión")
        };
        assert_eq!(d.base, base.firma_base());
        assert_eq!(d.cargar(&c.archivo)?[15], [0.0, 0.0, 0.125]);
        assert!(c.estado().deltas(d.base).is_empty());
        assert_eq!(c.resolver_receta("expresion:sonrisa")?.ids(), [id]);
        assert!(c.resolver_receta("cuerpo:sonrisa").is_err());
        m.escribir_obj(&c.base)?;
        assert!(c.resolver_receta("expresion:sonrisa").is_err());
        Ok(())
    }

    #[test]
    fn ensamblar_entrega_el_acabado_al_juez_sin_inventar_votos() -> io::Result<()> {
        let e = Escena::nueva("acabado")?;
        let mut c = e.abrir()?;
        c.ensamblador = |cuerpo, piezas, dir, reposo, acabado, peinado| {
            assert!(peinado.is_none());
            assert!(reposo.is_none() && piezas.is_empty());
            assert_eq!(acabado, Acabado::ANIME);
            Ok(ResultadoEnsamblaje {
                modelo: dir.join("personaje.obj"),
                glb: dir.join("personaje.glb"),
                preview: dir.join("preview.png"),
                anatomia: cuerpo.analizar_anatomia()?,
                ids: Vec::new(),
            })
        };
        let receta = c.resolver_receta("acabado:anime")?;
        assert!(c.ensamblar_receta(&receta)?.ids.is_empty());
        assert!(c
            .ensamblar("acabado:pesos,normales,outline")?
            .ids
            .is_empty());
        assert!(c.estado().recuerdos().is_empty());
        Ok(())
    }

    #[test]
    fn ensamblar_en_ram_sin_blender_y_votar() -> io::Result<()> {
        let e = Escena::nueva("ensamblar")?;
        let mut c = e.abrir()?;
        c.ingerir_carpeta(e.0.join("datos"))?;
        let id_cuerpo = c.estado().buscar("atletico")[0].id;
        let mut malla = c.base_obj()?;
        malla.vertices[15][2] += 0.25;
        let expresion = e.0.join("serio.obj");
        malla.escribir_obj(&expresion)?;
        let id_gesto = c.registrar_expresion("serio", expresion)?;
        let id_pieza = c.registrar_pieza(CategoriaPieza::Ojos, "verdes", e.0.join("base.obj"))?;
        let id_base =
            c.registrar_pieza(CategoriaPieza::CuerpoBase, "piloto", e.0.join("base.obj"))?;
        c.ensamblador = |cuerpo, piezas, dir, reposo, acabado, peinado| {
            assert!(peinado.is_none());
            assert_eq!(acabado, Acabado::default());
            assert!(
                reposo.is_some_and(|m| m.misma_topologia(cuerpo) && m.vertices != cuerpo.vertices)
            );
            assert_eq!(piezas.len(), 1);
            assert_eq!(piezas[0].0, CategoriaPieza::Ojos);
            assert!(piezas[0].1.is_file());
            let v = cuerpo.vertices[15];
            assert!((v[1] - 8.4).abs() < 1e-5);
            assert!((v[2] - 0.765).abs() < 1e-5);
            Ok(ResultadoEnsamblaje {
                modelo: dir.join("personaje.obj"),
                glb: dir.join("personaje.glb"),
                preview: dir.join("preview.png"),
                anatomia: cuerpo.analizar_anatomia()?,
                ids: vec![],
            })
        };
        let consulta =
            "cuerpo:atletico_alto@0.5 | expresion:serio@0.5 | ojos:verdes | cuerpo_base:piloto";
        let resultado = c.ensamblar(consulta)?;
        assert_eq!(resultado.ids, [id_cuerpo, id_gesto, id_base, id_pieza]);
        let mut receta = c.resolver_receta(consulta)?;
        assert_eq!(c.ensamblar_receta(&receta)?.ids, resultado.ids);
        receta.firma_base ^= 1;
        assert!(c.ensamblar_receta(&receta).is_err());
        c.evaluar(&resultado.ids, true)?;
        let c = e.abrir()?;
        for r in c.estado().recuerdos() {
            assert_eq!(r.exitos, u32::from(resultado.ids.contains(&r.id)));
        }
        assert_eq!(c.estado().sinergias()[0].exitos, 1);
        Ok(())
    }

    struct Escena(PathBuf);

    impl Drop for Escena {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    impl Escena {
        fn nueva(nombre: &str) -> io::Result<Self> {
            let dir = std::env::temp_dir().join(format!("doto3-{nombre}-{}", std::process::id()));
            fs::create_dir(&dir)?;
            let e = Self(dir);
            fs::create_dir(e.0.join("datos"))?;
            fs::create_dir(e.0.join("datos/sub"))?;
            let mut fuente = String::new();
            for (i, ancho) in [0.15, 0.16, 0.17, 0.22, 0.23, 0.27, 0.28, 0.10]
                .into_iter()
                .enumerate()
            {
                let y = if i == 7 { 8 } else { i };
                let x = ancho * 4.0;
                fuente.push_str(&format!("v -{x} {y} -0.64\nv {x} {y} 0.64\n"));
            }
            fuente.push_str("f 1 2 3\nf 2 3 4\n");
            fs::write(e.0.join("base.obj"), &fuente)?;
            let mut v = Malla::parsear(fuente.as_bytes())?;
            for p in &mut v.vertices {
                p[1] *= 1.1;
            }
            v.escribir_obj(e.0.join("datos/atletico_alto.obj"))?;
            for p in &mut v.vertices {
                p[0] *= 2.5;
            }
            v.escribir_obj(e.0.join("datos/sub/ancho.OBJ"))?;
            fs::write(
                e.0.join("datos/perfil.obj"),
                fuente.replace("f 1 2 3", "f 2 1 3"),
            )?;
            fs::write(e.0.join("datos/mal.obj"), "v 1 NaN 2")?;
            fs::write(e.0.join("datos/ignorar.txt"), "v 1 2")?;
            Ok(e)
        }

        fn abrir(&self) -> io::Result<Cerebro> {
            Cerebro::con_rutas(
                self.0.join("base.obj"),
                self.0.join("lotes"),
                self.0.join("doto.mem"),
            )
        }
    }

    #[test]
    fn ingerir_carpeta_distingue_caras_y_aisla_errores() -> io::Result<()> {
        let e = Escena::nueva("ingesta")?;
        let mut c = e.abrir()?;
        let r = c.ingerir_carpeta(e.0.join("datos"))?;
        assert_eq!((r.deltas, r.perfiles, r.errores, r.nuevos), (2, 1, 1, 3));
        assert!(r.detalles[0].contains("mal.obj"));
        assert_eq!(c.ingerir_carpeta(e.0.join("datos"))?.nuevos, 0);
        let c = e.abrir()?;
        let r = c.estado().buscar("atletico")[0];
        assert_eq!(r.etiquetas, ["atletico", "alto"]);
        let Contenido::DeltaMalla(d) = r.contenido else {
            panic!("Falta el delta")
        };
        let original = c.base_obj()?;
        assert_eq!(original.firma_base(), d.base);
        let datos = d.cargar(&c.archivo)?;
        let alta = aplicar_deltas(&original, &[(&datos, 1.0)])?;
        assert!((alta.analizar_anatomia()?.max[1] - 8.8).abs() < 1e-5);
        assert!(matches!(
            c.estado().buscar("perfil")[0].contenido,
            Contenido::PerfilAnatomico(_)
        ));
        Ok(())
    }

    #[test]
    fn excluye_copias_de_la_base_y_comparte_alias_de_deltas() -> io::Result<()> {
        let e = Escena::nueva("alias")?;
        let mut c = e.abrir()?;
        let carpeta = e.0.join("copias");
        fs::create_dir(&carpeta)?;
        fs::copy(&c.base, carpeta.join("neutro.obj"))?;
        c.ingerir_carpeta(&carpeta)?;
        let base = c.base_obj()?;
        assert!(Motor::cargar(&base, c.estado(), &c.archivo).is_err());
        c.ingerir_carpeta(e.0.join("datos"))?;
        fs::copy(
            e.0.join("datos/atletico_alto.obj"),
            carpeta.join("fuerte.obj"),
        )?;
        assert_eq!(c.ingerir_carpeta(&carpeta)?.nuevos, 0);
        let c = e.abrir()?;
        assert_eq!(c.estado().buscar("fuerte,alto").len(), 1);
        assert_eq!(
            c.estado().buscar("fuerte")[0].etiquetas,
            ["atletico", "alto", "fuerte"]
        );
        assert_eq!(
            Motor::cargar(&base, c.estado(), &c.archivo)?.deltas.len(),
            2
        );
        Ok(())
    }

    #[test]
    fn entrenar_auto_en_ram_y_curar_una_sola_vez() -> io::Result<()> {
        let e = Escena::nueva("motor")?;
        let mut c = e.abrir()?;
        assert!(c.entrenar_auto(8, 4).is_err());
        c.ingerir_carpeta(e.0.join("datos"))?;
        assert!(c.entrenar_auto(0, 1).is_err());
        assert!(c.entrenar_auto(10, 17).is_err());

        let base = c.base_obj()?;
        let motor = Motor::cargar(&base, c.estado(), &c.archivo)?;
        let serie = motor.simular(256, 16, 1)?;
        assert_eq!(serie, motor.simular(256, 16, 4)?);
        // Sustituye solo la frontera con Blender. Exige una única llamada con los 16 OBJ.
        c.renderizar = |rutas, destino| {
            assert_eq!(rutas.len(), 16);
            for ruta in rutas {
                assert_eq!(Malla::leer(ruta)?.vertices.len(), 16);
            }
            fs::File::create_new(destino)?.write_all(b"renderizador de prueba")
        };
        let lote = c.entrenar_auto(256, 16)?;
        assert_eq!(lote.candidatos, serie.mejores);
        assert_eq!(lote.exitos_auto + lote.fallos_auto, 256);
        assert!(lote.exitos_auto > 0 && lote.fallos_auto > 0);
        assert!(lote
            .candidatos
            .windows(2)
            .all(|p| p[0].puntaje >= p[1].puntaje));
        for (ruta, candidato) in lote.modelos.iter().zip(&lote.candidatos) {
            assert!(candidato.mezcla.iter().all(|x| (0.15..=1.).contains(&x.1)));
            let m = Malla::leer(ruta)?;
            assert!(base.misma_topologia(&m));
            assert_eq!(
                evaluar_canon_realista(&m.analizar_anatomia()?),
                candidato.puntaje
            );
        }
        let id = lote.lote_id;
        let mut c = e.abrir()?;
        assert!(c
            .estado()
            .recuerdos()
            .iter()
            .any(|r| r.exitos_auto + r.fallos_auto > 0));
        let antes = fs::read(&c.archivo)?;
        for seleccion in [&[0][..], &[17], &[1, 1]] {
            assert!(c.curar_lote(id, seleccion).is_err());
        }
        assert_eq!(antes, fs::read(&c.archivo)?);
        c.curar_lote(id, &[2, 5, 11])?;
        let mut c = e.abrir()?;
        assert!(c.estado().lote_curado(id));
        assert!(c.curar_lote(id, &[]).is_err());
        let exitos = c.estado().recuerdos().iter().map(|r| r.exitos).sum::<u32>();
        let esperados: usize = [1, 4, 10]
            .iter()
            .map(|&i: &usize| lote.candidatos[i].mezcla.len())
            .sum();
        assert_eq!(exitos as usize, esperados);
        Ok(())
    }

    #[test]
    fn un_render_fallido_no_publica_lote_ni_votos() -> io::Result<()> {
        let e = Escena::nueva("fallo")?;
        let mut c = e.abrir()?;
        c.ingerir_carpeta(e.0.join("datos"))?;
        let antes = fs::read(&c.archivo)?;
        c.renderizar = |modelos, _| {
            assert_eq!(modelos.len(), 2);
            Err(io::Error::other("Error de render simulado"))
        };
        assert!(c.entrenar_auto(2, 16).is_err());
        assert_eq!(fs::read(&c.archivo)?, antes);
        assert_eq!(fs::read_dir(&c.salidas)?.count(), 0);
        Ok(())
    }
}

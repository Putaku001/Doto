#![forbid(unsafe_code)]

use doto::{
    malla::Anatomia, memoria::Contenido, Cerebro, JuezBlender, Maestro, MaestroGemini,
    MaestroOpenAI, Nivel, Razonador, RespuestaMaestro, RevisorVisual, TutorLocal,
};
use std::env;
use std::io::{self, Write};
use std::path::Path;

const AYUDA: &str =
    "analizar <ruta.obj> | aprender <etiquetas> <ruta.py> | aprender_modelo <etiquetas> <ruta.obj>
ingerir <carpeta> | entrenar <iteraciones> [top_n] | curar <lote_id> <números o ninguno>
pieza <categoría> <etiquetas> <ruta.obj|glb|vrm> | expresion <etiquetas> <ruta.obj>
ensamblar <cuerpo:etiqueta | expresion:etiqueta | categoría:etiqueta> [| acabado:anime]
VRM automático o peinado:anime, peinado:largo, peinado:bob, peinado:corto, peinado:coletas
peinado:#503C86,0.32,0.13 o peinado:bob,#2E4A7D,0.21,0.12 (incompatible con cabello:)
Color sRGB y largos opcionales en metros (trasero 0.12..=1.0, flequillo 0.04..=0.25).
Acabados combinables: pesos,normales,outline
maestros | razonar <etiquetas> | <objetivo>
razonar_visual <ruta.png> | <etiquetas> | <objetivo>
razonar_visual autoriza enviar referencia y renders a la nube configurada para esta consulta.
Modo directo: doto base.obj <ensamblar|razonar|razonar_visual> \"<argumentos>\"
crear <etiquetas> | crear #<id_script> | estado | umbral <0..1> | salir";

struct Proveedores {
    local: io::Result<TutorLocal>,
    openai: io::Result<MaestroOpenAI>,
    gemini: io::Result<MaestroGemini>,
    preferencia: String,
}

type Proveedor<'a> = (&'a dyn Maestro, &'a dyn RevisorVisual);

impl Proveedores {
    fn desde_entorno() -> Self {
        Self {
            local: TutorLocal::desde_entorno(),
            openai: MaestroOpenAI::desde_entorno(),
            gemini: MaestroGemini::desde_entorno(),
            preferencia: env::var_os("DOTO_NUBE")
                .map(|s| s.to_string_lossy().trim().to_lowercase())
                .unwrap_or_else(|| "auto".into()),
        }
    }

    fn nube(&self) -> (&'static str, Option<Proveedor<'_>>) {
        let openai = self
            .openai
            .as_ref()
            .ok()
            .map(|p| (p as &dyn Maestro, p as &dyn RevisorVisual));
        let gemini = self
            .gemini
            .as_ref()
            .ok()
            .map(|p| (p as &dyn Maestro, p as &dyn RevisorVisual));
        match self.preferencia.as_str() {
            "auto" if openai.is_some() => ("OpenAI", openai),
            "auto" if gemini.is_some() => ("Gemini", gemini),
            "auto" => ("sin claves configuradas", None),
            "openai" => ("OpenAI", openai),
            "gemini" => ("Gemini", gemini),
            "ninguna" => ("deshabilitada", None),
            _ => (
                "DOTO_NUBE inválida, usa auto, openai, gemini o ninguna",
                None,
            ),
        }
    }

    fn mostrar(&self) {
        println!("Configuración local. La conexión se comprueba al consultar.");
        for (nombre, proveedor) in [
            (
                "Tutor local (llama.cpp)",
                self.local.as_ref().map(TutorLocal::modelo),
            ),
            ("OpenAI", self.openai.as_ref().map(MaestroOpenAI::modelo)),
            ("Gemini", self.gemini.as_ref().map(MaestroGemini::modelo)),
        ] {
            match proveedor {
                Ok(modelo) => println!("{nombre} | configurado | {modelo}"),
                Err(e) => println!("{nombre} | no disponible | {e}"),
            }
        }
        println!("Nivel 3 | {}", self.nube().0);
    }
}

fn estadisticas(r: &Razonador<'_>) {
    let s = r.estadisticas();
    println!(
        "Sesión | Memoria {} | Tutor local {} | Escaladas {} | Resueltas en nube {} | Fallidas {} | Revisiones aprobadas {} | Revisiones rechazadas {}",
        s.memoria, s.local, s.escaladas, s.nube, s.fallidas, s.revisiones_aprobadas, s.revisiones_rechazadas
    );
}

fn consulta(args: &str, visual: bool) -> io::Result<(Option<&Path>, &str, &str)> {
    let uso = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            if visual {
                "Uso: razonar_visual <ruta.png> | <etiquetas> | <objetivo>"
            } else {
                "Uso: razonar <etiquetas> | <objetivo>"
            },
        )
    };
    let (ruta, resto) = if visual {
        let (ruta, resto) = args.split_once('|').ok_or_else(uso)?;
        let ruta = ruta.trim().trim_matches('"');
        if ruta.trim().is_empty() {
            return Err(uso());
        }
        (Some(Path::new(ruta)), resto)
    } else {
        (None, args)
    };
    // Las barras restantes pertenecen a la orden modular del usuario.
    let (etiquetas, objetivo) = resto.split_once('|').ok_or_else(uso)?;
    if etiquetas.trim().is_empty() || objetivo.trim().is_empty() {
        return Err(uso());
    }
    Ok((ruta, etiquetas.trim(), objetivo.trim()))
}

fn razonar(c: &mut Cerebro, r: &mut Razonador<'_>, args: &str, visual: bool) -> io::Result<()> {
    let (ruta, etiquetas, objetivo) = consulta(args, visual)?;
    let resultado = match ruta {
        Some(png) => r.razonar_con_imagen(c, etiquetas, objetivo, png),
        None => r.razonar(c, etiquetas, objetivo),
    };
    estadisticas(r);
    let solucion = resultado?;
    let origen = match solucion.nivel {
        Nivel::Memoria => "Nivel 1 | memoria revalidada",
        Nivel::Local => "Nivel 2 | tutor local, habilidad guardada",
        Nivel::Nube => "Nivel 3 | nube, habilidad guardada",
    };
    println!(
        "{origen} | Recuerdo #{} | Intentos locales {}",
        solucion.id, solucion.intentos_locales
    );
    match solucion.propuesta {
        RespuestaMaestro::ScriptBpy(_) => println!(
            "Script bpy validado. Para generar este modelo usa crear #{}",
            solucion.id
        ),
        RespuestaMaestro::Receta(orden) => println!("Receta validada | ensamblar {orden}"),
    }
    if let Some(observaciones) = solucion.observaciones_visuales {
        println!(
            "Revisión visual | aprobada | {}",
            observaciones
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    for ruta in solucion.archivos {
        if ruta.file_name().is_some_and(|n| n == "auditoria.json") {
            mostrar_auditoria(&ruta)?;
        }
        println!("{}", ruta.display());
    }
    Ok(())
}

fn entrada(prompt: &str) -> io::Result<Option<String>> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut linea = String::new();
    match io::stdin().read_line(&mut linea)? {
        0 => Ok(None),
        _ => Ok(Some(linea.trim().to_owned())),
    }
}

fn mostrar(a: &Anatomia) {
    println!(
        "Vértices: {} | Caja XYZ: {:.5?} a {:.5?}",
        a.vertices, a.min, a.max
    );
    println!(
        "Ancho: {:?} | Profundidad: {:?} | Alto/ancho: {:.4} | Simetría: {}",
        a.eje_ancho,
        a.eje_ancho.profundidad(),
        a.proporcion,
        if a.simetrica { "sí" } else { "no" }
    );
    println!("Ancho por octavo (pies → cabeza): {:.5?}", a.perfil);
}

fn estado(c: &Cerebro) {
    let m = c.estado();
    println!(
        "Recuerdos: {} | Umbral HDC: {:.3}",
        m.recuerdos().len(),
        m.umbral()
    );
    for r in m.recuerdos() {
        let tipo = match &r.contenido {
            Contenido::ScriptBpy(_) => "ScriptBpy".to_owned(),
            Contenido::Receta { orden, .. } => format!("Receta, {orden}"),
            Contenido::DeltaMalla(d) => format!("DeltaMalla, {} vértices", d.vertices),
            Contenido::Expresion(d) => format!("Expresión, {} vértices", d.vertices),
            Contenido::PiezaModular { categoria, .. } => format!("Pieza, {categoria}"),
            Contenido::PerfilAnatomico(a) => {
                format!("PerfilAnatomico {:?}, {:.3}", a.eje_ancho, a.proporcion)
            }
        };
        println!(
            "#{} {} [{}] | {:.1}% | Éxitos: {} | Fallos: {}",
            r.id,
            r.etiquetas.join(", "),
            tipo,
            r.confianza() * 100.0,
            r.exitos,
            r.fallos
        );
        if matches!(r.contenido, Contenido::DeltaMalla(_)) {
            println!(
                "   Auto: {} éxitos / {} fallos | Peso: {:.3}",
                r.exitos_auto,
                r.fallos_auto,
                r.peso()
            );
        }
    }
    println!("Combinaciones: {} (hasta 12 por peso)", m.sinergias().len());
    let mut grupos: Vec<_> = m.sinergias().iter().collect();
    grupos.sort_by(|a, b| b.peso().total_cmp(&a.peso()));
    for s in grupos.into_iter().take(12) {
        println!(
            "Combinación {:?} | Peso: {:.1}% | Éxitos: {} | Fallos: {} | Auto: {}/{}",
            s.ids,
            s.peso() * 100.0,
            s.exitos,
            s.fallos,
            s.exitos_auto,
            s.fallos_auto
        );
    }
}

fn seleccion(texto: &str) -> io::Result<Vec<usize>> {
    let texto = texto.trim().to_lowercase();
    let texto = texto.strip_prefix("aprobar:").unwrap_or(&texto).trim();
    if texto == "ninguno" {
        return Ok(Vec::new());
    }
    texto
        .split(',')
        .map(|n| {
            n.trim().parse().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Escribe números separados por comas o ninguno",
                )
            })
        })
        .collect()
}

fn entrenar(c: &mut Cerebro, args: &str) -> io::Result<()> {
    let uso = || io::Error::other("Uso: entrenar <iteraciones> [top_n de 1 a 16]");
    let mut campos = args.split_whitespace();
    let iteraciones = campos.next().and_then(|n| n.parse().ok()).ok_or_else(uso)?;
    let top = campos
        .next()
        .map(str::parse)
        .transpose()
        .map_err(|_| uso())?
        .unwrap_or(doto::cerebro::MAX_CANDIDATOS);
    if campos.next().is_some() {
        return Err(uso());
    }
    println!("Evaluando {iteraciones} mezclas en RAM y preparando la cuadrícula…");
    let lote = c.entrenar_auto(iteraciones, top)?;
    println!(
        "Lote {} | {} hilos | RAM: {} ms | Total: {} ms",
        lote.lote_id,
        lote.hilos,
        lote.tiempo_ram.as_millis(),
        lote.tiempo_total.as_millis()
    );
    println!(
        "Canon automático | Éxitos: {} | Fallos: {}",
        lote.exitos_auto, lote.fallos_auto
    );
    for (i, candidato) in lote.candidatos.iter().enumerate() {
        let mezcla = candidato
            .mezcla
            .iter()
            .map(|(id, p)| format!("#{id} × {p:.3}"))
            .collect::<Vec<_>>();
        println!(
            "{:02} | {:.5} | {}",
            i + 1,
            candidato.puntaje,
            mezcla.join(", ")
        );
    }
    println!("Cuadrícula: {}", lote.cuadricula.display());
    println!(
        "Posiciones 1 a {} por filas. Escribe los números separados por comas, ninguno o pendiente.",
        lote.candidatos.len()
    );
    while let Some(linea) = entrada("aprobar: ")? {
        if linea.eq_ignore_ascii_case("pendiente") {
            break;
        }
        match seleccion(&linea).and_then(|v| c.curar_lote(lote.lote_id, &v)) {
            Ok(()) => {
                println!("Curación guardada.");
                return Ok(());
            }
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                eprintln!("Error: {e}");
            }
            Err(e) => return Err(e),
        }
    }
    println!(
        "Lote pendiente. Puedes retomarlo con curar {} <números o ninguno>.",
        lote.lote_id
    );
    Ok(())
}

fn votar(c: &mut Cerebro, ids: &[u32]) -> io::Result<()> {
    if ids.is_empty() {
        return Ok(());
    }
    while let Some(respuesta) = entrada("¿Apruebas el resultado? (s/n) ")? {
        let exito = match respuesta.to_lowercase().as_str() {
            "s" => true,
            "n" => false,
            _ => continue,
        };
        c.evaluar(ids, exito)?;
        println!("Evaluación guardada.");
        break;
    }
    Ok(())
}

fn mostrar_auditoria(ruta: &Path) -> io::Result<()> {
    println!("DOTO_AUDIT_JSON:{}", std::fs::read_to_string(ruta)?.trim());
    Ok(())
}

fn ensamblar(c: &Cerebro, args: &str) -> io::Result<Vec<u32>> {
    println!("Ensamblando el personaje…");
    let r = c.ensamblar(args)?;
    if let Some(ruta) = r.auditoria() {
        mostrar_auditoria(&ruta)?;
        println!(
            "Auditoría: {}\nEscena: {}",
            ruta.display(),
            r.glb.with_extension("blend").display()
        );
        for vista in doto::juez::VISTAS {
            println!("Vista: {}", r.glb.with_file_name(vista).display());
        }
    }
    println!("Recuerdos utilizados: {:?}", r.ids);
    println!(
        "GLB: {}\nOBJ: {}\nVista previa: {}",
        r.glb.display(),
        r.modelo.display(),
        r.preview.display()
    );
    mostrar(&r.anatomia);
    Ok(r.ids)
}

fn ejecutar(
    c: &mut Cerebro,
    r: &mut Razonador<'_>,
    proveedores: &Proveedores,
    linea: &str,
) -> io::Result<()> {
    let (cmd, args) = linea.split_once(char::is_whitespace).unwrap_or((linea, ""));
    let args = args.trim();
    match cmd {
        "maestros" => {
            proveedores.mostrar();
            estadisticas(r);
        }
        "razonar" | "razonar_visual" => razonar(c, r, args, cmd == "razonar_visual")?,
        "analizar" if !args.is_empty() => mostrar(&c.analizar(args.trim_matches('"'))?),
        "pieza" => {
            let uso = || io::Error::other("Uso: pieza <categoría> <etiquetas> <ruta.obj|glb|vrm>");
            let (categoria, resto) = args.split_once(char::is_whitespace).ok_or_else(uso)?;
            let (etiquetas, ruta) = resto
                .trim()
                .split_once(char::is_whitespace)
                .ok_or_else(uso)?;
            let id =
                c.registrar_pieza(categoria.parse()?, etiquetas, ruta.trim().trim_matches('"'))?;
            println!("Pieza #{id} registrada.");
        }
        "aprender" | "aprender_modelo" | "expresion" => {
            let (etiquetas, ruta) = args
                .split_once(char::is_whitespace)
                .ok_or_else(|| io::Error::other("Faltan las etiquetas o la ruta"))?;
            let ruta = ruta.trim().trim_matches('"');
            let id = if cmd == "aprender" {
                println!("Validando el script en Blender…");
                c.aprender_script(etiquetas, ruta)?
            } else if cmd == "expresion" {
                c.registrar_expresion(etiquetas, ruta)?
            } else {
                c.aprender_modelo(etiquetas, ruta)?
            };
            println!("Recuerdo #{id} guardado.");
        }
        "ensamblar" if !args.is_empty() => {
            let ids = ensamblar(c, args)?;
            votar(c, &ids)?;
        }
        "crear" if !args.is_empty() => {
            println!("Preparando modelo y vista previa…");
            let resultado = match args.strip_prefix('#').and_then(|id| id.parse::<u32>().ok()) {
                Some(id) => c.crear_script(id)?,
                None => c.crear(args)?,
            };
            println!("Recuerdos utilizados: {:?}", resultado.ids);
            if !resultado.omitidas.is_empty() {
                println!("Sin coincidencia: {}", resultado.omitidas.join(", "));
            }
            println!(
                "Modelo: {}\nVista previa: {}",
                resultado.modelo.display(),
                resultado.preview.display()
            );
            mostrar(&resultado.anatomia);
            votar(c, &resultado.ids)?;
        }
        "ingerir" if !args.is_empty() => {
            let r = c.ingerir_carpeta(args.trim_matches('"'))?;
            println!(
                "Deltas: {} | Perfiles: {} | Errores: {} | Recuerdos nuevos: {}",
                r.deltas, r.perfiles, r.errores, r.nuevos
            );
            for error in r.detalles {
                eprintln!("{error}");
            }
        }
        "entrenar" => entrenar(c, args)?,
        "curar" => {
            let (id, numeros) = args
                .split_once(char::is_whitespace)
                .ok_or_else(|| io::Error::other("Uso: curar <lote_id> <números o ninguno>"))?;
            let id = id
                .parse()
                .map_err(|_| io::Error::other("ID de lote inválido"))?;
            c.curar_lote(id, &seleccion(numeros)?)?;
            println!("Curación guardada.");
        }
        "estado" => {
            estado(c);
            estadisticas(r);
        }
        "umbral" => {
            c.fijar_umbral(
                args.parse()
                    .map_err(|_| io::Error::other("Ejemplo: umbral 0.68"))?,
            )?;
            println!("Umbral HDC guardado.");
        }
        "" => (),
        _ => println!("{AYUDA}"),
    }
    Ok(())
}

#[derive(Debug, PartialEq)]
enum OrdenDirecta {
    Ensamblar(String),
    Razonar { argumentos: String, visual: bool },
}

fn orden_directa(
    mut args: impl Iterator<Item = std::ffi::OsString>,
) -> io::Result<Option<OrdenDirecta>> {
    let uso = || {
        io::Error::other("Uso: doto base.obj <ensamblar|razonar|razonar_visual> \"<argumentos>\"")
    };
    let Some(comando) = args.next() else {
        return Ok(None);
    };
    let argumentos = args
        .next()
        .and_then(|s| s.into_string().ok())
        .ok_or_else(uso)?;
    if argumentos.trim().is_empty() || args.next().is_some() {
        return Err(uso());
    }
    let orden = match comando.to_str() {
        Some("ensamblar") => OrdenDirecta::Ensamblar(argumentos),
        Some("razonar" | "razonar_visual") => {
            let visual = comando == "razonar_visual";
            consulta(&argumentos, visual)?;
            OrdenDirecta::Razonar { argumentos, visual }
        }
        _ => return Err(uso()),
    };
    Ok(Some(orden))
}

fn error_cli(error: &io::Error) -> String {
    format!(
        "Error: {}",
        doto::razonador::diagnostico_nube(&error.to_string())
    )
}

fn main() {
    if let Err(error) = iniciar() {
        eprintln!("{}", error_cli(&error));
        std::process::exit(1);
    }
}

fn iniciar() -> io::Result<()> {
    let mut args = env::args_os().skip(1);
    let base = args.next().unwrap_or_else(|| "base.obj".into());
    let mut cerebro = Cerebro::nuevo(base)?;
    let orden = orden_directa(args)?;
    if let Some(OrdenDirecta::Ensamblar(receta)) = orden {
        return ensamblar(&cerebro, &receta).map(|_| ());
    }
    let proveedores = Proveedores::desde_entorno();
    let local = proveedores.local.as_ref().ok();
    let (nombre, seleccion) = proveedores.nube();
    let (nube, revisor) = seleccion.unzip();
    let mut razonador = Razonador::nuevo(&JuezBlender, local.map(|p| p as &dyn Maestro), nube)
        .con_revisores(local.map(|p| p as &dyn RevisorVisual), revisor);
    if let Some(OrdenDirecta::Razonar { argumentos, visual }) = orden {
        return razonar(&mut cerebro, &mut razonador, &argumentos, visual);
    }
    println!(
        "Doto v{} | Base: {}\n{AYUDA}",
        env!("CARGO_PKG_VERSION"),
        cerebro.base().display()
    );
    println!("Usa solo scripts de confianza. Separa etiquetas con comas sin espacios.");
    if nube.is_some() {
        println!("Si se agota el tutor local, la tarea y los diagnósticos se enviarán a {nombre}. Solo razonar_visual autoriza imágenes en la nube. DOTO_NUBE=ninguna desactiva la nube.");
    }
    let mut fallo = false;
    while let Some(linea) = entrada("doto> ")? {
        if linea == "salir" {
            break;
        }
        if let Err(error) = ejecutar(&mut cerebro, &mut razonador, &proveedores, &linea) {
            eprintln!("{}", error_cli(&error));
            fallo = true;
        }
    }
    if fallo && !std::io::IsTerminal::is_terminal(&io::stdin()) {
        return Err(io::Error::other("Se rechazó al menos una orden del lote"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errores_directos_son_legibles_y_no_revelan_datos_privados() {
        for modo in ["razonar", "razonar_visual", "ensamblar"] {
            let error = orden_directa([modo.into()].into_iter()).unwrap_err();
            assert!(error_cli(&error).starts_with("Error: Uso: doto"));
        }
        let privado = io::Error::other(r"C:\Users\prueba\imagen.png sk-falsa");
        assert_eq!(error_cli(&privado), "Error: [datos sensibles omitidos]");
        assert_eq!(
            error_cli(&io::Error::other("falló el ajuste")),
            "Error: falló el ajuste"
        );
        for estilo in ["largo", "bob", "corto", "coletas"] {
            assert!(AYUDA.contains(&format!("peinado:{estilo}")));
        }
    }

    #[test]
    fn modo_directo_respeta_rutas_recetas_y_aridad() -> io::Result<()> {
        let leer = |args: &[&str]| orden_directa(args.iter().map(std::ffi::OsString::from));
        assert_eq!(leer(&[])?, None);
        let receta = "cuerpo_base:vroid | peinado:anime";
        assert_eq!(
            leer(&["ensamblar", receta])?,
            Some(OrdenDirecta::Ensamblar(receta.into()))
        );
        for (comando, visual, args) in [
            ("razonar", false, "piloto | usa ropa:roja | peinado:anime"),
            (
                "razonar_visual",
                true,
                r#"C:\mis fotos\vista.png | piloto | iguala el pelo"#,
            ),
        ] {
            assert_eq!(
                leer(&[comando, args])?,
                Some(OrdenDirecta::Razonar {
                    argumentos: args.into(),
                    visual
                })
            );
        }
        for args in [
            vec!["ensamblar"],
            vec!["ensamblar", ""],
            vec!["razonar", "a"],
            vec!["razonar_visual", "a | b"],
            vec!["razonar", "a | b", "extra"],
            vec!["desconocida", "x"],
        ] {
            assert!(leer(&args).is_err());
        }
        Ok(())
    }

    #[test]
    fn consulta_visual_respeta_rutas_y_separadores_de_la_receta() -> io::Result<()> {
        let orden = "cabello:corto | acabado:anime";
        let args = format!(r#""C:\mis fotos\ejemplo.png" | piloto | {orden}"#);
        assert_eq!(
            consulta(&args, true)?,
            (
                Some(Path::new(r"C:\mis fotos\ejemplo.png")),
                "piloto",
                orden
            )
        );
        assert_eq!(
            consulta(&format!("piloto | {orden}"), false)?,
            (None, "piloto", orden)
        );
        for texto in [
            "archivo.png | prueba",
            " | prueba | objetivo",
            "a.png | | algo",
            "a.png | id |",
        ] {
            assert!(consulta(texto, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn aprobaciones_en_una_linea() {
        assert_eq!(seleccion("aprobar: 2, 5,11").unwrap(), [2, 5, 11]);
        assert!(seleccion("ninguno").unwrap().is_empty());
        assert!(seleccion("").is_err());
        assert!(seleccion("3,").is_err());
    }
}

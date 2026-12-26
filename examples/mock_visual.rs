#![forbid(unsafe_code)]

use serde_json::{json, Value};
use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const P1: &str = "cuerpo_base:vroid | ropa_superior:chaleco | ropa_inferior:cargo | calzado:botas | acabado:anime | peinado:#382862,0.34,0.13";
const P2: &str = "cuerpo_base:vroid | ropa_superior:chaleco | ropa_inferior:cargo | calzado:botas | acabado:anime | peinado:largo,#503C86,0.32,0.12";
const CORRECCION: &str = "Aclara el violeta y acorta el flequillo para despejar las cejas.";
const APROBACION: &str = "El violeta y el flequillo corregidos dejan visibles las cejas.";
const VISTAS: [&str; 5] = [
    "preview.png",
    "frente.png",
    "espalda.png",
    "perfil_izquierdo.png",
    "superior_34.png",
];
type Prueba<T> = Result<T, &'static str>;

fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(4 * bytes.len().div_ceil(3));
    for b in bytes.chunks(3) {
        let x = u32::from_be_bytes([0, b[0], *b.get(1).unwrap_or(&0), *b.get(2).unwrap_or(&0)]);
        for (i, bits) in [18, 12, 6, 0].into_iter().enumerate() {
            s.push(if i > b.len() {
                '='
            } else {
                ABC[((x >> bits) & 63) as usize] as char
            });
        }
    }
    s
}

fn solicitud(s: &TcpStream) -> Prueba<Value> {
    let mut r = BufReader::new(s.take(34 * 1024 * 1024));
    let mut cabecera = String::new();
    while !cabecera.ends_with("\r\n\r\n") {
        if r.read_line(&mut cabecera)
            .map_err(|_| "Cabecera ilegible")?
            == 0
            || cabecera.len() > 16384
        {
            return Err("Cabecera truncada o excesiva");
        }
    }
    if !cabecera.starts_with("POST /v1/chat/completions HTTP/1.")
        || cabecera.to_ascii_lowercase().contains("authorization:")
    {
        return Err("Método, destino o credenciales inesperados");
    }
    let n: usize = cabecera
        .lines()
        .filter_map(|s| s.split_once(':'))
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, n)| n.trim().parse().ok())
        .filter(|&n| n <= 32 * 1024 * 1024)
        .ok_or("Tamaño no válido")?;
    let mut body = vec![0; n];
    r.read_exact(&mut body).map_err(|_| "Cuerpo truncado")?;
    serde_json::from_slice(&body).map_err(|_| "Cuerpo JSON incorrecto")
}

fn responder(s: &mut TcpStream, status: &str, json: Value) -> io::Result<()> {
    let datos = json.to_string();
    write!(s,"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{datos}",datos.len())?;
    s.flush()
}

fn imagen(bloque: &Value, path: &Path) -> Prueba<usize> {
    let bytes = fs::read(path).map_err(|_| "Falta una imagen esperada")?;
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bloque["type"] != "image_url" {
        return Err("PNG o tipo de bloque inesperado");
    }
    let b64 = bloque["image_url"]["url"]
        .as_str()
        .and_then(|s| s.strip_prefix("data:image/png;base64,"))
        .ok_or("Falta la URL de datos PNG")?;
    if base64(&bytes) != b64 {
        return Err("Base64 distinto al archivo o imágenes en orden incorrecto");
    }
    Ok(bytes.len())
}

fn directorios(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut dirs = Vec::new();
    if path.exists() {
        for d in fs::read_dir(path)? {
            let p = d?.path();
            if p.is_dir() && p.join("auditoria.json").is_file() {
                dirs.push(p);
            }
        }
    }
    Ok(dirs)
}

struct Caso {
    sesion: PathBuf,
    referencia: PathBuf,
    memoria: Vec<u8>,
    fecha: SystemTime,
    revisadas: Vec<PathBuf>,
}

impl Caso {
    fn validar(&mut self, n: usize, peticion: &Value) -> Prueba<(Value, String)> {
        if !(1..=4).contains(&n) {
            return Err("Se produjo una llamada adicional al tutor o al revisor");
        }
        let mem = self.sesion.join("doto.mem");
        if fs::read(&mem).map_err(|_| "Memoria ilegible")? != self.memoria
            || fs::metadata(&mem).and_then(|m| m.modified()).ok() != Some(self.fecha)
        {
            return Err("Escritura en memoria antes de aprobar");
        }
        let propuesta = n == 1 || n == 3;
        let receta = if n <= 2 { P1 } else { P2 };
        let system = peticion["messages"][0]["content"]
            .as_str()
            .ok_or("Falta el contrato de sistema")?;
        if !system.contains(if propuesta { "tipo" } else { "aprobado" }) {
            return Err("Contrato de sistema incorrecto");
        }
        let user = peticion["messages"][1]["content"]
            .as_array()
            .ok_or("Contenido del usuario no es un arreglo")?;
        if user.len() != if propuesta { 2 } else { 7 } || user[0]["type"] != "text" {
            return Err("Cantidad u orden de bloques inválido");
        }
        let texto = user[0]["text"].as_str().ok_or("Texto ausente")?;
        let normal = texto.to_lowercase();
        if [
            ":\\",
            ":/",
            "/users/",
            "\\users\\",
            "/home/",
            "/tmp/",
            "\\\\",
            "authorization:",
            "x-goog-api-key:",
        ]
        .iter()
        .any(|s| normal.contains(s))
        {
            return Err("El texto contiene datos privados");
        }
        let mut cantidades = vec![imagen(&user[1], &self.referencia)?];
        let mut detalle = String::new();
        let respuesta = if propuesta {
            if ["largo", "bob", "corto", "coletas"]
                .iter()
                .any(|estilo| !texto.contains(&format!("peinado:{estilo}")))
            {
                return Err("El tutor no recibió los cuatro estilos");
            }
            if n == 3 {
                if !texto.contains(CORRECCION) {
                    return Err("El segundo intento no recibió la observación de rechazo");
                }
                detalle.push_str(" Corrección del rechazo recibida.");
            }
            detalle.push_str(if n == 1 {
                " Peinado #382862,0.34,0.13."
            } else {
                " Peinado largo,#503C86,0.32,0.12."
            });
            json!({"tipo":"receta","contenido":receta})
        } else {
            let mut nuevas = directorios(&self.sesion.join("salidas"))
                .map_err(|_| "No se pudieron enumerar las salidas")?;
            nuevas.retain(|p| !self.revisadas.contains(p));
            if nuevas.len() != 1 {
                return Err("Se esperaba un ensamblaje nuevo en salidas");
            }
            let dir = &nuevas[0];
            let audit: Value = serde_json::from_slice(
                &fs::read(dir.join("auditoria.json")).map_err(|_| "Falta auditoría")?,
            )
            .map_err(|_| "Auditoría JSON no válida")?;
            if audit["ok"] != true
                || audit["stats"]["post_export"] != true
                || audit["stats"]["garments"] != 3
            {
                return Err("Fallo de auditoría o cantidad de prendas inesperada");
            }
            if !texto.contains("peinado:")
                || !texto.contains(receta.split("peinado:").last().unwrap())
            {
                return Err("Revisión sin receta de peinado correcta");
            }
            for campo in [
                "hair_vertices",
                "exported_hair_vertices",
                "hair_triangles",
                "hair_face_clipping",
                "garment_body_clipping",
            ] {
                let n = audit["stats"][campo].as_u64().ok_or("Métrica ausente")?;
                if !texto.contains(&format!("\"{campo}\":{n}")) {
                    return Err("Revisión sin métricas geométricas verificables");
                }
            }
            for (k, archivo) in VISTAS.iter().enumerate() {
                cantidades.push(imagen(&user[k + 2], &dir.join(archivo))?);
            }
            self.revisadas.push(dir.clone());
            let observaciones = if n == 2 { CORRECCION } else { APROBACION };
            detalle = format!(
                " Auditoría y receta verificadas. {} {observaciones}",
                if n == 2 { "Rechazo." } else { "Aprobación." }
            );
            json!({"aprobado":n==4,"observaciones":observaciones})
        };
        let registro=format!("#{n} {}. {} PNG verificados byte por byte, tamaños originales {cantidades:?}. Memoria intacta.{detalle}",if propuesta{"Propuesta"}else{"Revisión"},cantidades.len());
        Ok((
            json!({"choices":[{"message":{"role":"assistant","content":respuesta.to_string()},"finish_reason":"stop"}]}),
            registro,
        ))
    }
}

fn main() -> io::Result<()> {
    let args = env::args_os()
        .skip(1)
        .map(PathBuf::from)
        .collect::<Vec<_>>();
    let [sesion, referencia, control] = args.as_slice() else {
        return Err(io::Error::other(
            "Uso: mock.exe sesion referencia.png control",
        ));
    };
    fs::create_dir_all(control)?;
    if control.join("stop").exists()
        || control.join("url.txt").exists()
        || !directorios(&sesion.join("salidas"))?.is_empty()
        || !referencia.is_file()
    {
        return Err(io::Error::other(
            "Se necesitan referencia, directorio de control nuevo y salidas vacías",
        ));
    }
    let mem = sesion.join("doto.mem");
    let mut caso = Caso {
        sesion: sesion.clone(),
        referencia: referencia.clone(),
        memoria: fs::read(&mem)?,
        fecha: mem.metadata()?.modified()?,
        revisadas: vec![],
    };
    let servidor = TcpListener::bind(("127.0.0.1", 0))?;
    servidor.set_nonblocking(true)?;
    let mut log = File::create(control.join("mock.log"))?;
    let mut n = 0;
    let mut valido = true;
    let inicio = Instant::now();
    fs::write(control.join("count.txt"), "0")?;
    fs::write(
        control.join("url.txt"),
        format!("http://{}/v1/chat/completions", servidor.local_addr()?),
    )?;
    while !control.join("stop").exists() && inicio.elapsed() < Duration::from_secs(1500) {
        let mut conexion = match servidor.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(40));
                continue;
            }
            Err(e) => return Err(e),
        };
        n += 1;
        conexion.set_nonblocking(false)?;
        conexion.set_read_timeout(Some(Duration::from_secs(15)))?;
        let resultado = solicitud(&conexion).and_then(|v| caso.validar(n, &v));
        let (status, salida) = match resultado {
            Ok((respuesta, registro)) if valido => {
                writeln!(log, "{registro}")?;
                ("200 OK", respuesta)
            }
            otro => {
                valido = false;
                writeln!(log, "#{n} FALLO {}", otro.err().unwrap_or("Fallo anterior"))?;
                ("400 Bad Request", json!({"error":"Fallo de prueba"}))
            }
        };
        log.flush()?;
        fs::write(control.join("count.txt"), n.to_string())?;
        if responder(&mut conexion, status, salida).is_err() {
            valido = false;
            writeln!(log, "#{n} Respuesta no entregada")?;
        }
    }
    valido &= n == 4 && control.join("stop").exists();
    writeln!(
        log,
        "Total de peticiones {n}. Validación del mock {}.",
        if valido { "correcta" } else { "fallida" }
    )?;
    if !valido {
        return Err(io::Error::other(
            "Prueba de integración incompleta o fallida",
        ));
    }
    Ok(())
}

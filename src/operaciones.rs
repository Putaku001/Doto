//! Traduce las propuestas nuevas del razonador a operaciones de Blender.
//! Solo se interpolan factores numéricos ya analizados. Los scripts de confianza
//! registrados con el comando `aprender` siguen el flujo original.
use std::io;

pub(crate) const INSTRUCCIONES: &str = "\
Para script_bpy escribe una operación por línea, sin bloques Markdown. \
Puedes combinar altura(1.15), hombros(1.25) y cintura(0.80). \
Estas directivas usan plantillas de Doto y detectan el ancho del cuerpo. \
También se admite obj.scale.z *= 1.15 con eje x, y o z. \
Puedes incluir import bpy y obj = bpy.context.active_object. \
Usa factores multiplicativos de 0.5 a 1.5 distintos de 1, una vez por destino. \
altura y scale.z comparten destino. No uses otras instrucciones.";

fn invalido(mensaje: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, mensaje)
}

fn operacion(linea: &str) -> Option<(&str, &str)> {
    if let Some((ruta, factor)) = linea.split_once("*=") {
        let ruta = ruta.trim_end();
        let eje = ruta
            .strip_prefix("obj.scale.")
            .or_else(|| ruta.strip_prefix("bpy.context.active_object.scale."))?;
        return matches!(eje, "x" | "y" | "z").then_some((eje, factor));
    }
    let (nombre, factor) = linea.strip_suffix(')')?.split_once('(')?;
    let nombre = nombre.trim_end();
    matches!(nombre, "altura" | "hombros" | "cintura").then_some((nombre, factor))
}

/// Las plantillas se incorporan al compilar. Si cambia su parámetro de
/// referencia se rechaza la operación en vez de aplicar el valor de ejemplo.
fn plantilla(nombre: &str, factor: f32) -> io::Result<String> {
    let (fuente, marca, valor) = match nombre {
        "altura" => (
            include_str!("../ejemplos/altura.py"),
            "1.15",
            factor.to_string(),
        ),
        "hombros" => (
            include_str!("../ejemplos/hombros.py"),
            "0.25",
            format!("({factor} - 1.0)"),
        ),
        "cintura" => (
            include_str!("../ejemplos/cintura.py"),
            "0.20",
            format!("(1.0 - {factor})"),
        ),
        _ => return Err(invalido("Plantilla desconocida")),
    };
    let cuerpo = fuente
        .lines()
        .filter(|linea| !linea.starts_with('#') && *linea != "import bpy")
        .collect::<Vec<_>>()
        .join("\n");
    if cuerpo.matches(marca).count() != 1 {
        return Err(io::Error::other("Parámetro de plantilla ambiguo o ausente"));
    }
    Ok(cuerpo.replace(marca, &valor))
}

/// Genera el único bloque que se debe entregar al Juez y guardar si este lo acepta.
pub(crate) fn preparar_script(texto: &str) -> io::Result<String> {
    let mut destinos = Vec::new();
    let mut bloques = Vec::new();
    for (i, original) in texto.lines().enumerate() {
        let linea = original.split_once('#').map_or(original, |(s, _)| s).trim();
        if matches!(linea, "" | "import bpy")
            || linea.split_once('=').is_some_and(|(obj, valor)| {
                obj.trim() == "obj" && valor.trim() == "bpy.context.active_object"
            })
        {
            continue;
        }
        let (nombre, literal) = operacion(linea)
            .ok_or_else(|| invalido(&format!("Operación bpy no admitida en la línea {}", i + 1)))?;
        let factor = literal
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|n| (0.5..=1.5).contains(n) && *n != 1.0)
            .ok_or_else(|| invalido("Usa un factor numérico de 0.5 a 1.5 distinto de 1"))?;
        let destino = if nombre == "altura" { "z" } else { nombre };
        if destinos.contains(&destino) {
            return Err(invalido("Destino repetido en la propuesta bpy"));
        }
        destinos.push(destino);
        bloques.push(match nombre {
            "x" | "y" | "z" => format!("bpy.context.active_object.scale.{nombre} *= {factor}"),
            _ => plantilla(nombre, factor)?,
        });
    }
    if bloques.is_empty() {
        return Err(invalido("Falta una operación bpy efectiva"));
    }
    // La siguiente plantilla debe ver la caja y la matriz ya actualizadas.
    let cuerpo = bloques.join("\nbpy.context.view_layer.update()\n");
    Ok(format!("import bpy\n{cuerpo}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regenera_escalas_sin_copiar_texto_del_maestro() -> io::Result<()> {
        let codigo = preparar_script(
            "import bpy\r\nobj = bpy.context.active_object\nobj.scale.x *= 0.5 # comentario\n\
             bpy.context.active_object.scale.y*=1.5\nobj.scale.z *= 1.15e0",
        )?;
        assert_eq!(
            codigo,
            "import bpy\nbpy.context.active_object.scale.x *= 0.5\n\
            bpy.context.view_layer.update()\nbpy.context.active_object.scale.y *= 1.5\n\
            bpy.context.view_layer.update()\nbpy.context.active_object.scale.z *= 1.15\n"
        );
        Ok(())
    }

    #[test]
    fn personaliza_plantillas_y_respeta_el_eje_del_juez() -> io::Result<()> {
        let codigo = preparar_script("altura(1.12)\nhombros(1.2)\ncintura(0.9)")?;
        assert!(codigo.contains("Matrix.Diagonal((1.0, 1.0, 1.12, 1.0))"));
        assert!(codigo.contains("(1.2 - 1.0) * peso"));
        assert!(codigo.contains("(1.0 - 0.9) * peso"));
        assert_eq!(codigo.matches("[_eje_ancho]").count(), 2);
        Ok(())
    }

    #[test]
    fn rechaza_bloques_vacios_ambiguos_o_con_instrucciones_externas() {
        assert!(INSTRUCCIONES.contains("altura"));
        for propuesta in [
            "",
            "import bpy\n# sin cambios",
            "altura(1.0)",
            "cintura(NaN)",
            "obj.scale.z *= inf",
            "obj.scale.x *= 1.51",
            "obj.scale.y *= 0.49",
            "obj.scale.z *= 1.2\naltura(0.8)",
            "cintura(0.5)\ncintura(1.5)",
            "import os\nhombros(1.3)",
            "bpy.ops.wm.save_as_mainfile()",
            "altura(1.2)\nopen('salida','w')",
            "obj.scale.x *= 1.2; print(42)",
            "hombros(1.1 + 0.1)",
            "obj.scale.w *= 1.1",
            "otra.scale.z *= 1.1",
        ] {
            assert!(preparar_script(propuesta).is_err(), "{propuesta:?}");
        }
    }
}

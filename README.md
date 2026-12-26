# Doto

Doto es una biblioteca y una CLI en Rust para analizar mallas OBJ, combinar deformaciones en memoria y ensamblar personajes 3D con Blender en segundo plano. La versión 0.7.0 incluye cuatro estilos de cabello, ajuste de prendas por esqueleto, auditoría de geometría y revisión visual opcional.

## Primer uso en Windows

Instala Rust estable y PowerShell 7. Desde la raíz del repositorio puedes compilar y analizar el maniquí incluido sin Blender ni claves de API.

```powershell
cargo build --locked
@('analizar base.obj', 'estado', 'salir') | .\target\debug\doto.exe base.obj
```

Para abrir la consola interactiva ejecuta `.\target\debug\doto.exe base.obj`. La memoria DOTO4, las piezas, los deltas y los resultados se guardan en el directorio de trabajo. Inicia Doto en una carpeta distinta para mantener otra sesión.

## Ensamblar el piloto incluido

Para generar geometría y renders necesitas Blender 5.3 en el PATH o en `DOTO_BLENDER`. El siguiente ejemplo registra las piezas de [piloto](piloto/), ingiere [las variaciones OBJ](muestras/) y ensambla el personaje sin usar proveedores de IA. Ejecútalo en un clon nuevo para mantener tu memoria de trabajo separada.

```powershell
$env:DOTO_BLENDER = 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
$env:DOTO_NUBE = 'ninguna'
Get-Content -LiteralPath .\piloto\receta.txt -Encoding utf8 | .\target\debug\doto.exe base.obj
```

El resultado se guarda en una subcarpeta de `salidas/` con `personaje.glb`, `personaje.obj` y `preview.png`.

## Usar un cuerpo VRoid propio

Con un VRM articulado sin cabello, registra el cuerpo y ejecuta la receta desde la consola de Doto. Sustituye la ruta por la de tu archivo.

```text
pieza cuerpo_base vroid "mi personaje.vrm"
ensamblar cuerpo_base:vroid | acabado:anime | peinado:bob,#2E4A7D,0.21,0.12
```

Los estilos disponibles son `largo`, `bob`, `corto` y `coletas`. El color es sRGB y los largos se expresan en metros. Elige entre una pieza `cabello:` y el generador `peinado:`. El modo auditado añade una escena BLEND, cuatro ángulos de inspección y `auditoria.json`. La auditoría mide penetraciones en reposo y comprueba el GLB reimportado.

## Proveedores y privacidad

La CLI lee variables del entorno. Para configurar un proveedor, copia [.env.example](.env.example) como `.env` sin sobrescribir una configuración existente. Edita la copia local y carga las variables en la misma sesión de PowerShell.

```powershell
.\pruebas\cargar_env.ps1
.\target\debug\doto.exe base.obj
```

- `maestros` muestra los proveedores configurados. La conexión se comprueba al consultar.
- `razonar etiquetas | objetivo` prueba memoria, tutor local y, si está habilitada, nube. La nube puede recibir el objetivo y diagnósticos saneados.
- `razonar_visual referencia.png | etiquetas | objetivo` autoriza enviar la referencia y las vistas generadas a los proveedores habilitados para esa consulta. Puede consumir cuota.
- `DOTO_NUBE=ninguna` desactiva la nube y `DOTO_LOCAL_URL=ninguna` desactiva el tutor local.

Mantén las credenciales fuera de Git. Usa solo scripts de Blender de confianza. El comando `aprender` los ejecuta para validarlos.

## Verificación

```powershell
cargo fmt --check
cargo build --locked
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
.\pruebas\probar_cargar_env.ps1
```

Las pruebas unitarias funcionan sin servicios externos. Los guiones `probar_estilos.ps1`, `probar_revision.ps1` y `probar_real.ps1` son integraciones opcionales que requieren la sesión privada del piloto VRoid y sus activos. Esa sesión, las imágenes personales y los resultados generados se excluyen del repositorio. `probar_real.ps1` realiza solicitudes reales al proveedor configurado.

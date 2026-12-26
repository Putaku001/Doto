# Doto

**Doto es un cerebro modular que aprende, razona y crea en tu propio equipo.** Lo estamos construyendo para que pueda aprender en cualquier campo. La idea es que, cuando le enseñes a hacer algo, pueda repetirlo por su cuenta, comprobar el resultado y mejorar con tus correcciones.

**La creación de personajes 3D es su primer campo de aprendizaje.** Imagina que le enseñas dos versiones del mismo personaje, una con hombros más anchos y otra con piernas más largas. Doto mide qué cambió en cada una, recuerda ambos cambios por separado y puede combinarlos para crear un tercer personaje. Cuando eliges qué resultados conservar, esas decisiones influyen en las combinaciones que probará después.

## Cómo funciona el cerebro

- **Ojos.** Observa la geometría, mide las proporciones y detecta diferencias entre los ejemplos que le das.
- **Memoria.** Conserva lo aprendido entre sesiones y registra qué habilidades funcionan bien juntas.
- **Razonamiento.** Ante una tarea, busca primero una habilidad que ya conoce y comprueba si sigue funcionando. Si necesita ayuda, puede consultar a un tutor.
- **Manos.** Combina lo aprendido en memoria y controla Blender para crear personajes, vestirlos, peinarlos y verlos desde distintos ángulos.
- **Aprendizaje.** Prueba variaciones, evalúa los resultados y aprende de tus elecciones. Antes de recordar una solución propuesta por un tutor, exige que pase las comprobaciones técnicas y, cuando está habilitada, la revisión visual.

El núcleo de Doto está escrito en Rust y funciona sin un modelo de IA integrado. Los modelos de IA pueden participar como **maestros opcionales**. Una vez que Doto ha aprendido una solución, puede volver a comprobarla y usarla sin consultar al maestro.

## Primera lección en Windows

En la versión 0.7.0 puedes enseñarle seis cambios de proporciones y comprobar qué recuerda al volver a abrirlo. Solo necesitas Rust estable y PowerShell 7. Ejecuta estos comandos desde la raíz de una copia nueva del repositorio, sin Blender ni claves de API.

```powershell
cargo build --locked
@('analizar base.obj', 'ingerir muestras', 'salir') | .\target\debug\doto.exe base.obj
@('estado', 'salir') | .\target\debug\doto.exe base.obj
```

La primera ejecución compara las [seis muestras](muestras/) con el cuerpo base, guarda las diferencias y termina. Verás `Recuerdos nuevos: 6`. La segunda abre Doto de nuevo y muestra esos seis recuerdos con sus etiquetas, sin volver a leer los ejemplos.

Para abrir la consola interactiva ejecuta `.\target\debug\doto.exe base.obj`. Doto guarda su memoria (`doto.mem`, formato DOTO4), las piezas, los cambios de geometría y los resultados en el directorio de trabajo. Inicia Doto en otra carpeta para mantener una sesión independiente.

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

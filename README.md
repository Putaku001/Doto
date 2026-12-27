# Doto Core v3.5

**Doto es un cerebro modular que aprende, razona y crea en tu propio equipo.** Lo estamos construyendo para que pueda aprender en cualquier campo. La idea es que, cuando le enseñes a hacer algo, pueda repetirlo por su cuenta, comprobar el resultado y mejorar con tus correcciones.

La creación de personajes 3D fue su primer campo de aprendizaje. En la v3.5 puedes darle también un tema como hardware de PC o programación en Rust. El [núcleo](src/core/mod.rs) organiza el tema en conceptos, propone relaciones entre acciones y resultados, y guarda lo que ha observado para decidir qué practicar después. Este ciclo funciona sin un modelo de lenguaje.

## Primera sesión en Windows

Con Rust estable y las herramientas de compilación de Windows instaladas, abre PowerShell en la raíz del repositorio y ejecuta el lanzador en modo de estudio.

```powershell
.\doto_start.cmd -NoBlender -StudyOnly
```

El lanzador compila Doto y descarga los componentes que falten en `runtime/`. Para esta primera sesión puedes dejar Google Drive sin configurar. Cuando aparezca `doto>`, prueba un ciclo corto.

```text
aprende hardware de pc --ciclos 1
grafo
salir
```

Vuelve a abrir Doto y escribe `grafo` para consultar lo que conservó. El panel muestra el progreso que estima el propio programa. Si faltan observaciones, el motor puede usar señales simuladas. Para saber si una habilidad funciona en la práctica hay que comprobar el resultado de la tarea.

## Cómo funciona el cerebro

- **Sentidos.** Los [módulos de visión y audio](src/core/senses/) convierten señales como cambios en pantalla, texto y subtítulos en observaciones.
- **Razonamiento.** El [grafo causal](src/core/mind/) registra hipótesis, acciones, resultados esperados y evidencias. El [motor](src/core/engine_v35.rs) usa ese historial para elegir qué concepto practicar.
- **Manos.** La rama [V.Art](src/v_art/) emplea un [puente con Blender](bridge/doto_bridge.py) para trabajar sobre personajes 3D. Para usarla con Blender 5.3 instalado, arranca con `.\doto_start.cmd` y consulta `ayuda`. [V.Pro](src/v_pro/) está reservada para desarrollo futuro.
- **Memoria.** Cada equipo guarda su parte del grafo en `knowledge/shards/`. Con Google Drive configurado puedes combinar lo aprendido en varios equipos.

## Datos y conexiones

El modo de estudio evita la práctica con herramientas externas. Doto puede buscar el tema en internet y observar la pantalla si faltan otras señales. Cierra las ventanas con información privada antes de una sesión.

La sincronización con Drive es opcional. Si la quieres usar, copia [.env.example](.env.example) a `.env` sin sobrescribir tus ajustes, configura las credenciales de escritorio y la carpeta de Drive, y asigna un `DOTO_NODE_ID` distinto a cada equipo. Usa `drive status` para consultar el estado, `drive login` para autorizar la cuenta y `sync` para sincronizar el grafo. Con Drive autorizado, Doto también puede sincronizar al iniciar y cerrar la sesión.

Conserva en privado `.env`, `runtime/drive_token.json`, la memoria de `knowledge/`, los materiales de `study_inbox/` y los resultados de `output/`. El repositorio incluye las instrucciones para aportar [material de estudio](study_inbox/README.txt) y [mallas propias](assets/base_meshes/README.txt).

## Compilación y pruebas

```powershell
cargo build --locked
cargo test --locked
```

El identificador del núcleo es `Core.3.5.0`. El paquete Rust mantiene la versión `0.8.0` en [Cargo.toml](Cargo.toml).

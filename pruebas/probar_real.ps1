#requires -Version 7.0
<#
.SYNOPSIS
Comprueba el Nivel 3 y el aprendizaje de una receta de peinado con el VRoid del piloto.
.DESCRIPTION
Envía la referencia y, si se genera el modelo, cinco vistas a la API de Gemini.
La segunda corrida arranca sin credenciales ni proveedores. Cada ejecución reemplaza
solo target/prueba-real y target/prueba-real-vistas. Ejecutar desde PowerShell 7 en Windows.
#>
param(
    [string]$Imagen,
    [string]$RutaEnv = (Join-Path $PSScriptRoot '..\.env')
)

$ErrorActionPreference = 'Stop'
$raiz = (Resolve-Path -LiteralPath "$PSScriptRoot\..").Path
$target = Join-Path $raiz 'target'
$origen = Join-Path $raiz 'sesion-v0.6.2'
$sesion = Join-Path $target 'prueba-real'
$vistas = Join-Path $target 'prueba-real-vistas'
$informe = Join-Path $raiz 'Doto-v0.7.0-prueba-real.txt'
$cli = Join-Path $target 'debug\doto.exe'
$objetivo = 'referencia.png | prueba_real_v1 | Responde con una receta usando únicamente cuerpo_base:vroid y acabado:anime (sin prendas adicionales). Analiza solo el cabello de la imagen de referencia y añade el bloque peinado: eligiendo el estilo (largo, bob, corto o coletas), el color hexadecimal sRGB y los largos en metros que mejor imiten el peinado de la referencia. Evalúa únicamente el peinado y la visibilidad de los ojos.'
$orden = @('..\..\base.obj', 'razonar_visual', $objetivo)
$utf8 = [Text.UTF8Encoding]::new($false)
$registro = [Collections.Generic.List[string]]::new()
$config = @{}
$reservados = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)

function Importar-ConfiguracionPrueba {
    $previas = @{}
    try {
        & "$PSScriptRoot\cargar_env.ps1" -RutaEnv $RutaEnv -Anteriores $previas
        foreach ($nombre in $previas.Keys) {
            $valor = [Environment]::GetEnvironmentVariable($nombre, 'Process')
            if (![string]::IsNullOrWhiteSpace($valor)) {
                [void]$reservados.Add($valor.Trim())
                if ($nombre -in 'DOTO_BLENDER','GEMINI_API_KEY','DOTO_NUBE','DOTO_GEMINI_MODEL') {
                    $config[$nombre] = $valor.Trim()
                }
            }
        }
    } finally {
        # El entorno se restaura incluso antes de arrancar Cargo o Blender.
        foreach ($nombre in $previas.Keys) {
            Set-Item -LiteralPath ('Env:' + $nombre) -Value $previas[$nombre]
        }
    }
    foreach ($nombre in 'GEMINI_API_KEY','OPENAI_API_KEY') {
        $anterior = [Environment]::GetEnvironmentVariable($nombre, 'Process')
        if (![string]::IsNullOrWhiteSpace($anterior)) { [void]$reservados.Add($anterior.Trim()) }
    }
    if ($config.DOTO_NUBE -ne 'gemini' -or !$config.GEMINI_API_KEY -or !$config.DOTO_GEMINI_MODEL) {
        throw 'La prueba requiere el proveedor indicado, su clave y un modelo explícito en .env.'
    }
    if (!$config.DOTO_BLENDER -or ![IO.File]::Exists($config.DOTO_BLENDER)) {
        throw 'Configura DOTO_BLENDER con la ruta al ejecutable instalado.'
    }
}

function Proteger-TextoPrueba([string]$Texto) {
    # Las rutas de la copia temporal se guardan de forma relativa.
    $Texto = $Texto.Replace($sesion + '\', '', [StringComparison]::OrdinalIgnoreCase)
    foreach ($valor in ($reservados | Sort-Object -Property Length -Descending)) {
        $Texto = $Texto.Replace($valor, '[configuración omitida]', [StringComparison]::OrdinalIgnoreCase)
    }
    $Texto = [regex]::Replace($Texto, '(?im)^.*(?:AIza|(?:^|[^\w])sk-|authorization:|bearer\s|x-goog-|x-api-|://|[a-z]:[/\\]|\\\\|/home/|/users/|/tmp/).*$', '[dato privado omitido]')
    foreach ($valor in $reservados) {
        if ($Texto.Contains($valor, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Salida bloqueada por el filtro de privacidad.'
        }
    }
    if ($Texto -match 'AIza') { throw 'Se bloqueó una posible credencial.' }
    return $Texto
}

function Guardar-TextoPrueba([string]$Archivo, [string]$Texto) {
    $limpio = Proteger-TextoPrueba $Texto
    if (Test-Path -LiteralPath $Archivo) {
        $existente = Get-Item -LiteralPath $Archivo -Force
        if ($existente.LinkType -or $existente.PSIsContainer) { throw 'Destino de informe no válido.' }
    }
    [IO.File]::WriteAllText($Archivo, $limpio, $utf8)
}

function Invocar-ProcesoPrueba {
    param(
        [string]$Programa, [string[]]$Argumentos, [string]$Directorio = $sesion,
        [string]$Entrada, [switch]$ConNube, [int]$Limite = 450
    )
    $inicio = [Diagnostics.ProcessStartInfo]::new()
    $inicio.FileName = $Programa
    $inicio.WorkingDirectory = $Directorio
    $inicio.UseShellExecute = $false
    $inicio.CreateNoWindow = $true
    $inicio.RedirectStandardInput = $true
    $inicio.RedirectStandardOutput = $true
    $inicio.RedirectStandardError = $true
    $inicio.StandardOutputEncoding = $utf8
    $inicio.StandardErrorEncoding = $utf8
    $inicio.StandardInputEncoding = $utf8
    foreach ($arg in $Argumentos) { $inicio.ArgumentList.Add($arg) }
    foreach ($k in 'GEMINI_API_KEY','OPENAI_API_KEY','DOTO_OPENAI_MODEL','DOTO_GEMINI_MODEL',
                  'DOTO_LOCAL_MODEL','DOTO_LOCAL_URL','DOTO_NUBE','DOTO_BLENDER') {
        [void]$inicio.Environment.Remove($k)
    }
    if ($Programa -eq $cli) {
        $inicio.Environment['DOTO_BLENDER'] = $config.DOTO_BLENDER
        # Ni una URL heredada ni otro servicio que escuche en 8080 deben recibir el PNG.
        $inicio.Environment['DOTO_LOCAL_URL'] = 'ninguna'
        $inicio.Environment['DOTO_NUBE'] = 'ninguna'
        if ($ConNube) {
            foreach ($clave in 'DOTO_NUBE','DOTO_GEMINI_MODEL','GEMINI_API_KEY') {
                $inicio.Environment[$clave] = $config[$clave]
            }
        }
    }
    $proc = [Diagnostics.Process]::new()
    $proc.StartInfo = $inicio
    try {
        $cron = [Diagnostics.Stopwatch]::StartNew()
        [void]$proc.Start()
        $stdout = $proc.StandardOutput.ReadToEndAsync()
        $stderr = $proc.StandardError.ReadToEndAsync()
        if ($Entrada) { $proc.StandardInput.WriteLine($Entrada) }
        $proc.StandardInput.Close()
        if (!$proc.WaitForExit(1000 * $Limite)) {
            $proc.Kill($true)
            throw 'Tiempo de proceso agotado.'
        }
        $cron.Stop()
        return [pscustomobject]@{
            Codigo = $proc.ExitCode
            Ms = $cron.ElapsedMilliseconds
            Texto = ($stdout.GetAwaiter().GetResult() + $stderr.GetAwaiter().GetResult()).TrimEnd()
        }
    } finally { $proc.Dispose() }
}

function Reiniciar-CarpetaPrueba([string]$Carpeta) {
    $destino = [IO.Path]::GetFullPath($Carpeta)
    if ($destino -notin @($sesion, $vistas) -or [IO.Path]::GetDirectoryName($destino) -ne $target) {
        throw 'Directorio de ensayo no permitido.'
    }
    if (Test-Path -LiteralPath $destino) {
        $elemento = Get-Item -LiteralPath $destino -Force
        if ($elemento.LinkType -or !$elemento.PSIsContainer -or $elemento.FullName -ne $destino) {
            throw 'No se admite un enlace como carpeta de ensayo.'
        }
        foreach ($item in Get-ChildItem -LiteralPath $destino -Force -Recurse) {
            if ($item.LinkType -or $item.Name -like '.env*') {
                throw 'Se rechazó la limpieza por contener enlaces o configuración local.'
            }
        }
        Remove-Item -LiteralPath $destino -Recurse -Force
    }
    [void][IO.Directory]::CreateDirectory($destino)
}

function Preparar-ImagenPrueba([string]$Fuente) {
    Add-Type -AssemblyName System.Drawing
    $png = Join-Path $sesion 'referencia.png'
    $extension = [IO.Path]::GetExtension($Fuente)
    if ($extension -eq '.png') {
        if ((Get-Item -LiteralPath $Fuente).Length -ge 6MB) { throw 'El PNG debe pesar menos de 6 MiB.' }
        [IO.File]::Copy($Fuente, $png)
    } else {
        $temporal = Join-Path $sesion 'decodificada.png'
        $imagenDotNet = $null
        try {
            try { $imagenDotNet = [Drawing.Image]::FromFile($Fuente) }
            catch {
                if ($extension -ne '.webp') { throw }
                # GDI+ no siempre ofrece un decodificador WebP. Blender lo lee en
                # ese caso y System.Drawing sigue siendo el codificador del PNG.
                $expr = 'import bpy, sys; im = bpy.data.images.load(sys.argv[-2]); s = bpy.context.scene; s.view_settings.view_transform = "Standard"; s.render.image_settings.file_format = "PNG"; s.render.image_settings.color_mode = "RGBA"; im.save_render(sys.argv[-1], scene=s)'
                $r = Invocar-ProcesoPrueba $config.DOTO_BLENDER @('--background','--factory-startup','--disable-autoexec','--python-exit-code','1','--python-expr',$expr,'--',$Fuente,$temporal)
                if ($r.Codigo -ne 0) { throw 'No se pudo decodificar WebP.' }
                $imagenDotNet = [Drawing.Image]::FromFile($temporal)
            }
            $imagenDotNet.Save($png, [Drawing.Imaging.ImageFormat]::Png)
        } finally {
            if ($imagenDotNet) { $imagenDotNet.Dispose() }
            if ([IO.File]::Exists($temporal)) { [IO.File]::Delete($temporal) }
        }
    }
    $tam = (Get-Item -LiteralPath $png).Length
    if ($tam -le 0 -or $tam -ge 6MB) { throw 'Se requiere un PNG no vacío menor de 6 MiB.' }
    $copia = [Drawing.Image]::FromFile($png)
    try {
        if ($copia.RawFormat.Guid -ne [Drawing.Imaging.ImageFormat]::Png.Guid) {
            throw 'Formato de referencia inválido.'
        }
        $registro.Add("Referencia PNG | $($copia.Width) x $($copia.Height) | $tam bytes")
    } finally { $copia.Dispose() }
}

function Obtener-InventarioPrueba {
    Get-ChildItem -LiteralPath $sesion -File -Force -Recurse | Sort-Object FullName | ForEach-Object {
        $ruta = [IO.Path]::GetRelativePath($sesion, $_.FullName)
        "$ruta $($_.LastWriteTimeUtc.Ticks) $((Get-FileHash -LiteralPath $_.FullName).Hash)"
    }
}

function Comprobar-SalidaBlender([string]$Carpeta) {
    $nombres = 'preview.png','frente.png','espalda.png','perfil_izquierdo.png','superior_34.png','auditoria.json'
    foreach ($nombre in $nombres) {
        $f = Get-Item -LiteralPath (Join-Path $Carpeta $nombre)
        if ($f.LinkType -or !$f.Length) { throw 'Artefacto ausente o no válido.' }
        if ($nombre -eq 'auditoria.json') {
            $json = [IO.File]::ReadAllText($f.FullName).Trim()
            if ((Proteger-TextoPrueba $json) -cne $json) { throw 'La auditoría contiene información privada.' }
            $doc = ConvertFrom-Json -InputObject $json
            $registro.Add("DOTO_AUDIT_JSON:$json")
        }
        Copy-Item -LiteralPath $f.FullName -Destination $vistas
    }
    $registro.Add('Se copiaron las cinco vistas y la auditoría a target/prueba-real-vistas.')
    $correcto = $doc.ok -and $doc.stats.post_export -and $doc.stats.garments -eq 0 -and
                $doc.stats.exported_garments -eq 0 -and $doc.stats.exported_hair_vertices -ge 1 -and
                $doc.stats.exported_hair_vertices -le 15000
    $movimiento = Join-Path $sesion 'movimiento.json'
    $referencia = Join-Path $sesion 'piezas\21c25000aec9c632.glb'
    foreach ($caso in 'auditoria','movimiento_vroid') {
        $opciones = @('--background','--factory-startup','--disable-autoexec','--python-exit-code','1',
                      '--python',"$raiz\blender\probar_$caso.py",'--')
        if ($caso -eq 'auditoria') { $opciones += @($Carpeta, '--sin-ropa') }
        else { $opciones += @("$Carpeta\personaje.glb", $referencia, $movimiento, '--sin-ropa') }
        $proceso = Invocar-ProcesoPrueba $config.DOTO_BLENDER $opciones
        $registro.Add("probar_$caso.py --sin-ropa | código $($proceso.Codigo) | $($proceso.Ms) ms")
        $lineas = $proceso.Texto -split '\r?\n'
        foreach ($linea in $lineas) {
            if ($linea -match '^(DOTO_(AUDIT|MOTION)_JSON:|Rechazo confirmado )') {
                $registro.Add((Proteger-TextoPrueba $linea))
            }
        }
        if ($proceso.Codigo -ne 0) { $correcto = $false; continue }
        if ($caso -eq 'auditoria') {
            $mensajes = @($lineas -match '^DOTO_AUDIT_JSON:')
            if (@($lineas -match '^Rechazo confirmado ').Count -ne 7 -or $mensajes.Count -ne 1) {
                $correcto = $false
            } else {
                $revision = ConvertFrom-Json -InputObject ($mensajes[0] -replace '^DOTO_AUDIT_JSON:', '')
                if (!$revision.ok -or !$revision.stats.post_export -or $revision.stats.exported_hair_vertices -ne $doc.stats.exported_hair_vertices) {
                    $correcto = $false
                }
            }
        } else {
            $giro = Get-Content -LiteralPath $movimiento -Raw -Encoding utf8 | ConvertFrom-Json
            if (!$giro.ok -or $giro.stats.hair_invalid_weights -ne 0 -or
                $giro.stats.hair_rigid -ne $doc.stats.exported_hair_vertices -or
                @($giro.stats.garments_moved.PSObject.Properties).Count -ne 0) {
                $correcto = $false
            }
        }
    }
    return $correcto
}

function Registrar-CorridaPrueba([int]$Numero, $Resultado) {
    $registro.Add('')
    $registro.Add("Corrida $Numero | código $($Resultado.Codigo) | $($Resultado.Ms) ms")
    $registro.Add((Proteger-TextoPrueba $Resultado.Texto))
}

$registro.Add('Doto v0.7.0 | Prueba real de peinado con referencia visual')
$registro.Add([DateTimeOffset]::Now.ToString('o'))
$registro.Add('Se omiten valores de configuración y rutas privadas. Los tiempos incluyen toda la ejecución de la CLI.')
$estado = 'Error de preparación.'
$etapa = 'configuración'
$aprobada = $false
$primera = $null
$verificacion = $false
$antes = $null
$memoria = Join-Path $sesion 'doto.mem'
$preparada = $false

# El helper valida la sintaxis antes de exportar. Sus errores no contienen valores.
Importar-ConfiguracionPrueba
try {
    $etapa = 'localización de la referencia'
    if (!$Imagen) {
        $Imagen = @('jpg','png','jpeg','webp') | ForEach-Object { Join-Path $raiz "referencia_prueba.$_" } |
            Where-Object { [IO.File]::Exists($_) } | Select-Object -First 1
    }
    if (!$Imagen) { throw 'Falta referencia_prueba.jpg o referencia_prueba.png.' }
    $fuente = (Get-Item -LiteralPath $Imagen).FullName
    if ([IO.Path]::GetExtension($fuente) -notin '.jpg','.jpeg','.webp','.png') {
        throw 'Formato de imagen no admitido.'
    }
    $etapa = 'preparación de la copia de prueba'
    if (!(Test-Path -LiteralPath $target)) { [void][IO.Directory]::CreateDirectory($target) }
    if ((Get-Item -LiteralPath $target -Force).LinkType) { throw 'El destino es un enlace.' }
    foreach ($directorio in $sesion,$vistas) {
        if ($fuente.StartsWith($directorio + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Usa una referencia fuera de las carpetas de salida.'
        }
        Reiniciar-CarpetaPrueba $directorio
    }
    # Solo datos de entrada. Nunca se copian las salidas históricas ni dotfiles.
    $hashOriginal = (Get-FileHash -LiteralPath "$origen\doto.mem").Hash
    Copy-Item -LiteralPath "$origen\doto.mem" -Destination $sesion
    foreach ($sub in 'piezas','deltas') {
        if (!(Test-Path -LiteralPath "$origen\$sub")) { continue }
        [void][IO.Directory]::CreateDirectory("$sesion\$sub")
        foreach ($archivo in Get-ChildItem -LiteralPath "$origen\$sub" -File) {
            if (!$archivo.LinkType -and $archivo.Name -match '^[0-9a-f]{16}\.(obj|glb|delta)$') {
                Copy-Item -LiteralPath $archivo.FullName -Destination "$sesion\$sub"
            }
        }
    }
    $antes = (Get-FileHash -LiteralPath $memoria).Hash
    if ($antes -ne $hashOriginal -or !(Test-Path -LiteralPath "$sesion\piezas\21c25000aec9c632.glb")) {
        throw 'Sesión incompleta.'
    }
    $preparada = $true
    $registro.Add("DOTO4 inicial | SHA-256 $antes")
    $etapa = 'verificación de Blender 5.3'
    $version = Invocar-ProcesoPrueba $config.DOTO_BLENDER @('--version')
    if ($version.Codigo -ne 0 -or $version.Texto -notmatch '(?m)^Blender 5\.3\.\d+') {
        throw 'Se requiere Blender 5.3.'
    }
    $registro.Add($Matches[0])
    $etapa = 'conversión o verificación de la referencia PNG menor de 6 MiB'
    Preparar-ImagenPrueba $fuente
    $etapa = 'cargo build --locked'
    $cargo = (Get-Command cargo -CommandType Application).Source
    $compilacion = Invocar-ProcesoPrueba $cargo @('build','--locked') -Directorio $raiz
    if ($compilacion.Codigo -ne 0 -or ![IO.File]::Exists($cli)) { throw 'Falló la compilación.' }
    $registro.Add('cargo build --locked | código 0')
    $etapa = 'comprobación de maestros'
    $estadoProveedores = Invocar-ProcesoPrueba $cli @('..\..\base.obj') -Entrada ([string]::Join([Environment]::NewLine, @('maestros','salir'))) -ConNube
    if ($estadoProveedores.Codigo -ne 0 -or $estadoProveedores.Texto -notmatch '(?m)^Gemini \| configurado \|' -or
        $estadoProveedores.Texto -notmatch '(?m)^Nivel 3 \| Gemini\r?$') {
        throw 'El proveedor solicitado no está disponible.'
    }
    $registro.Add('maestros | proveedor de Nivel 3 configurado y seleccionado. Tutor local desactivado.')
    $registro.Add("razonar_visual | $objetivo")
    $etapa = 'consulta real y revisión visual'
    $primera = Invocar-ProcesoPrueba $cli $orden -ConNube
    Registrar-CorridaPrueba 1 $primera
    $despues = (Get-FileHash -LiteralPath $memoria).Hash
    $intacta = $antes -eq $despues
    $registro.Add("DOTO4 tras la primera corrida | SHA-256 $despues | intacta $intacta")
    $aprobada = $primera.Codigo -eq 0 -and !$intacta -and
        $primera.Texto -match '(?m)^Nivel 3 \|' -and $primera.Texto -match '(?m)^Revisión visual \| aprobada \|' -and
        $primera.Texto -match '(?m)^Receta validada \| .*peinado:' -and
        $primera.Texto -match 'Revisiones aprobadas 1 \| Revisiones rechazadas 0'
    if ($aprobada) {
        $estado = 'Revisión aprobada y receta guardada. Pendiente de verificar la segunda corrida.'
        $etapa = 'revalidación en memoria sin proveedores'
        $inventario = @(Obtener-InventarioPrueba)
        $segunda = Invocar-ProcesoPrueba $cli $orden
        Registrar-CorridaPrueba 2 $segunda
        $final = @(Obtener-InventarioPrueba)
        $verificacion = $segunda.Codigo -eq 0 -and $segunda.Texto -match '(?m)^Nivel 1 \| .*Intentos locales 0' -and
            $segunda.Texto -match 'Memoria 1 \| Tutor local 0 \| Escaladas 0' -and
            $segunda.Texto -match 'Revisiones aprobadas 0 \| Revisiones rechazadas 0' -and
            !(Compare-Object $inventario $final -CaseSensitive)
        $registro.Add("Proveedores y claves retirados del segundo proceso. Nivel 1 y solo lectura verificados $verificacion. Archivos comparados por nombre, fecha y SHA-256 $($inventario.Count).")
        $estado = if ($verificacion) { 'Aprobada y recuperada en Nivel 1.' } else { 'Falló la verificación de Nivel 1.' }
    } else {
        $estado = if (!$intacta) { 'Error de integridad. Cambio inesperado en la memoria de prueba.' }
                  elseif ($primera.Texto -match 'Revisiones rechazadas 1') { 'Rechazo visual de Nivel 3. Memoria intacta.' }
                  else { 'No se obtuvo aprobación visual. Memoria intacta.' }
        $registro.Add('Corrida 2 omitida al faltar una aprobación y absorción verificadas.')
    }
    $etapa = 'regresiones de Blender'
    $salidas = @()
    if (Test-Path -LiteralPath "$sesion\salidas") {
        $salidas = @(Get-ChildItem -LiteralPath "$sesion\salidas" -Directory |
            Where-Object { (Test-Path -LiteralPath "$($_.FullName)\personaje.glb") -and (Test-Path -LiteralPath "$($_.FullName)\personaje.blend") })
    }
    if ($salidas.Count -eq 1) {
        $regresion = Comprobar-SalidaBlender $salidas[0].FullName
        $registro.Add("Regresiones de Blender correctas $regresion.")
        if (!$regresion) { $estado += ' Falló una regresión.'; $verificacion = $false }
    } else {
        $registro.Add('Sin salida GLB y BLEND única. No se pueden ejecutar las regresiones ni copiar renders.')
        $verificacion = $false
    }
} catch {
    $estado = "Prueba interrumpida durante $etapa."
    $verificacion = $false
    # Solo mensajes internos de este guion. Nunca volcar la excepción de una
    # biblioteca, una línea de configuración, el entorno o la traza del proceso.
    if ($_.Exception -is [Management.Automation.RuntimeException] -and $_.Exception.Message -match '^(Falta referencia_|Formato de imagen|Se requiere |Usa una referencia|El PNG debe|La auditoría contiene|El proveedor solicitado)') {
        $registro.Add((Proteger-TextoPrueba $_.Exception.Message))
    }
} finally {
    if ($preparada) {
        if ($hashOriginal -ne (Get-FileHash -LiteralPath "$origen\doto.mem").Hash) {
            $estado = 'Cambió el archivo de memoria original.'
            $verificacion = $false
        } else { $registro.Add('La memoria original conserva su SHA-256.') }
    }
    $registro.Add($estado)
    $texto = Proteger-TextoPrueba ($registro -join [Environment]::NewLine)
    Guardar-TextoPrueba $informe ($texto + [Environment]::NewLine)
    $config.Clear()
    $reservados.Clear()
    Write-Output $texto
}
if (!$verificacion) { throw 'Prueba real sin aprobación completa. Consulta Doto-v0.7.0-prueba-real.txt.' }

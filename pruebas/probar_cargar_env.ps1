# Ejercita el cargador con un archivo temporal ficticio, incluso en los casos de error.
$ErrorActionPreference = 'Stop'
$cargador = Join-Path $PSScriptRoot 'cargar_env.ps1'
$ruta = Join-Path ([IO.Path]::GetTempPath()) ('doto-env-' + [Guid]::NewGuid().ToString('N') + '.txt')
$original = @{}
foreach ($clave in 'DOTO_NUBE','GEMINI_API_KEY','DOTO_PRUEBA_A','DOTO_PRUEBA_B','DOTO_PRUEBA_C') {
    $original[$clave] = [Environment]::GetEnvironmentVariable($clave, 'Process')
}

function Confirmar-CondicionDotoEnv([bool]$Cumple, [string]$Caso) {
    if (!$Cumple) { throw "Error en la prueba de carga de .env ($Caso)." }
}

function Confirmar-RechazoDotoEnv([string]$Patron) {
    $mensaje = ''
    $copia = @{}
    try {
        $null = & $cargador -RutaEnv $ruta -Anteriores $copia
    } catch {
        $mensaje = $_.Exception.Message
    }
    Confirmar-CondicionDotoEnv ($mensaje -match $Patron -and $mensaje -notmatch 'ficticio|tu_clave_aqui') 'diagnóstico'
    Confirmar-CondicionDotoEnv ($copia.Count -eq 0 -and $env:DOTO_NUBE -ceq 'ninguna' -and
        $env:GEMINI_API_KEY -ceq 'ficticio_anterior' -and $null -eq $env:DOTO_PRUEBA_A) 'rechazo atómico'
}

try {
    $env:DOTO_NUBE = 'ninguna'
    $env:GEMINI_API_KEY = 'ficticio_anterior'
    $env:DOTO_PRUEBA_A = $null
    Confirmar-RechazoDotoEnv 'no existe'
    foreach ($final in @('', 'GEMINI_API_KEY=', 'GEMINI_API_KEY="   "', "GEMINI_API_KEY='tu_clave_aqui'")) {
        [IO.File]::WriteAllLines($ruta, @('DOTO_PRUEBA_A=ficticio', 'DOTO_NUBE=GeMiNi', $final))
        Confirmar-RechazoDotoEnv 'GEMINI_API_KEY'
    }
    foreach ($mal in @('ficticio', 'DOTO_* = ficticio', 'DOTO_PRUEBA_B="ficticio', 'doto_prueba_a=ficticio')) {
        [IO.File]::WriteAllLines($ruta, @('DOTO_PRUEBA_A=ficticio', $mal))
        Confirmar-RechazoDotoEnv 'línea 2'
    }

    [IO.File]::WriteAllLines($ruta, @(
        '  # comentario', '', ' DOTO_NUBE = gemini ', "GEMINI_API_KEY='ficticio=1#2'",
        'DOTO_PRUEBA_A="C:\Carpeta de prueba\archivo.exe"',
        'DOTO_PRUEBA_B=$(throw "ficticio")', 'DOTO_PRUEBA_C="$env:DOTO_NUBE"'
    ))
    $copia = @{}
    $respuesta = @(& $cargador -RutaEnv $ruta -Anteriores $copia *>&1)
    Confirmar-CondicionDotoEnv ($respuesta.Count -eq 0) 'silencio'
    Confirmar-CondicionDotoEnv ($env:DOTO_NUBE -ceq 'gemini' -and $env:GEMINI_API_KEY -ceq 'ficticio=1#2') 'comillas'
    Confirmar-CondicionDotoEnv ($env:DOTO_PRUEBA_A -ceq 'C:\Carpeta de prueba\archivo.exe' -and
        $env:DOTO_PRUEBA_B -ceq '$(throw "ficticio")' -and $env:DOTO_PRUEBA_C -ceq '$env:DOTO_NUBE') 'literales'
    Confirmar-CondicionDotoEnv ($copia.Count -eq 5 -and $copia.GEMINI_API_KEY -ceq 'ficticio_anterior' -and
        $copia.ContainsKey('DOTO_PRUEBA_A') -and $null -eq $copia.DOTO_PRUEBA_A) 'valores anteriores'
    foreach ($entrada in $copia.GetEnumerator()) {
        Set-Item -LiteralPath ('Env:' + $entrada.Key) -Value $entrada.Value
    }
    Confirmar-CondicionDotoEnv ($null -eq $env:DOTO_PRUEBA_A -and $env:GEMINI_API_KEY -ceq 'ficticio_anterior') 'restauración'
    [IO.File]::WriteAllText($ruta, 'DOTO_NUBE=ninguna')
    $respuesta = @(& $cargador -RutaEnv $ruta *>&1)
    Confirmar-CondicionDotoEnv ($respuesta.Count -eq 0 -and $env:DOTO_NUBE -ceq 'ninguna') 'sin proveedor'
} finally {
    foreach ($entrada in $original.GetEnumerator()) {
        Set-Item -LiteralPath ('Env:' + $entrada.Key) -Value $entrada.Value
    }
    if ([IO.File]::Exists($ruta)) { [IO.File]::Delete($ruta) }
}
'Carga de .env verificada con datos ficticios. Nueve rechazos y dos configuraciones válidas.'

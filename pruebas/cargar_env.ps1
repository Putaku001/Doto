# PowerShell 7. Lee datos literales sin evaluar código ni expandir variables.
# -Anteriores permite al llamador restaurar las variables en su bloque finally.
param(
    [string]$RutaEnv = (Join-Path $PSScriptRoot '..\.env'),
    [hashtable]$Anteriores
)
$ErrorActionPreference = 'Stop'
try {
    $archivo = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($RutaEnv)
    if (![IO.File]::Exists($archivo)) { throw 'ausente' }
    $lineas = [IO.File]::ReadAllLines($archivo, [Text.UTF8Encoding]::new($false, $true))
} catch {
    throw 'El archivo .env no existe o no se pudo leer. Verifica -RutaEnv y la codificación UTF-8.'
}

# Validar el archivo completo antes de cambiar el entorno del proceso.
$variables = @{}
$numero = 0
foreach ($linea in $lineas) {
    $numero++
    $texto = $linea.Trim()
    if (!$texto -or $texto.StartsWith('#')) { continue }
    $separador = $texto.IndexOf('=')
    if ($separador -lt 1 -or $texto.Contains([char]0)) {
        throw "Asignación inválida en la línea $numero de .env."
    }
    $clave = $texto.Substring(0, $separador).Trim()
    if ($clave -cnotmatch '^[A-Za-z_][A-Za-z0-9_]*$' -or $variables.ContainsKey($clave)) {
        throw "Nombre inválido o repetido en la línea $numero de .env."
    }
    $valor = $texto.Substring($separador + 1).Trim()
    if ($valor.StartsWith('"') -or $valor.StartsWith("'")) {
        if ($valor.Length -lt 2 -or $valor[-1] -ne $valor[0]) {
            throw "Comillas sin cerrar en la línea $numero de .env."
        }
        $valor = $valor.Substring(1, $valor.Length - 2)
    }
    $variables[$clave] = $valor
}

$nube = if ($variables.ContainsKey('DOTO_NUBE')) { $variables['DOTO_NUBE'] } else { $env:DOTO_NUBE }
if (([string]$nube).Trim() -eq 'gemini') {
    $api = ([string]$variables['GEMINI_API_KEY']).Trim()
    if (!$api -or $api -match '^(tu[_ -](clave|api[_ -]?key)[_ -]aqu[ií]|your[_ -]api[_ -]?key[_ -]here)$') {
        throw 'Configura GEMINI_API_KEY en .env. Falta la clave, está vacía o conserva la plantilla.'
    }
}

$previas = @{}
try {
    foreach ($entrada in $variables.GetEnumerator()) {
        $clave = $entrada.Key
        $previas[$clave] = [Environment]::GetEnvironmentVariable($clave, 'Process')
        if ($null -ne $Anteriores) { $Anteriores[$clave] = $previas[$clave] }
        Set-Item -LiteralPath "Env:$clave" -Value $entrada.Value
    }
} catch {
    foreach ($entrada in $previas.GetEnumerator()) {
        Set-Item -LiteralPath ('Env:' + $entrada.Key) -Value $entrada.Value
    }
    throw 'No se pudo aplicar la configuración de .env al proceso.'
}

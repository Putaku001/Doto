# Requiere PowerShell 7 y Blender 5.3. No escribe en la sesión de referencia.
param(
    [string]$SesionBase = (Join-Path $PSScriptRoot '..\sesion-v0.6.2'),
    [string]$Blender = $env:DOTO_BLENDER,
    [ValidateSet('largo','bob','corto','coletas','tunica')]
    [string[]]$Casos = @('largo','bob','corto','coletas','tunica')
)
$ErrorActionPreference = 'Stop'
$raiz = (Resolve-Path "$PSScriptRoot\..").Path
$referencia = (Resolve-Path -LiteralPath $SesionBase).Path
$vrm = Join-Path $referencia 'piezas\21c25000aec9c632.glb'
if (!(Test-Path -LiteralPath $vrm -PathType Leaf)) { throw 'Falta el VRoid del piloto' }
if (!$Blender) { $Blender = 'blender.exe' }
$programa = (Get-Command -Name $Blender -CommandType Application).Source
$lote = Join-Path $raiz ('target\estilos-' + [Guid]::NewGuid().ToString('N'))
$antes = $env:DOTO_BLENDER
$nube = $env:DOTO_NUBE
$recetas = @{
    largo = 'largo,#382862,0.34,0.13'
    bob = 'bob,#2E4A7D'
    corto = 'corto,#5A3E2B'
    coletas = 'coletas,#8A3B6A'
    tunica = 'bob,#2E4A7D'
}

function Confirmar-EscenaDoto([string]$nombre, [string[]]$argumentos, [string]$destino) {
    $script = Join-Path $raiz "blender\probar_$nombre.py"
    $opciones = @('--background','--factory-startup','--disable-autoexec','--python-exit-code','1',
                  '--python', ('"' + $script + '"'), '--')
    foreach ($argumento in $argumentos) { $opciones += '"' + $argumento + '"' }
    $proceso = Start-Process -WindowStyle Hidden -FilePath $programa -ArgumentList $opciones -Wait -PassThru -WorkingDirectory $destino -RedirectStandardOutput "$destino\$nombre.log" -RedirectStandardError "$destino\$nombre.err"
    $log = Get-Content "$destino\$nombre.log","$destino\$nombre.err" -Encoding utf8
    $log | Select-String 'DOTO_.*JSON:|Error:|Traceback'
    if ($proceso.ExitCode -ne 0) { throw "Error en $nombre. Revisar $destino" }
}

Push-Location -LiteralPath $raiz
try {
    $env:DOTO_BLENDER = $programa
    $env:DOTO_NUBE = 'ninguna'
    cargo build --locked --bin doto
    if ($LASTEXITCODE -ne 0) { throw 'Error de compilación' }
    New-Item -ItemType Directory -Path $lote | Out-Null
    "Lote $lote"
    $cli = Join-Path $lote 'doto.exe'
    Copy-Item -LiteralPath "$raiz\target\debug\doto.exe" -Destination $cli
    foreach ($caso in $Casos) {
        $dir = Join-Path $lote $caso
        New-Item -ItemType Directory -Path $dir | Out-Null
        Copy-Item -LiteralPath "$referencia\doto.mem","$referencia\piezas" -Destination $dir -Recurse
        Set-Location -LiteralPath $dir
        $superior = 'chaleco'
        if ($caso -eq 'tunica') {
            $superior = 'tunica'
            & "$PSScriptRoot\crear_prenda.ps1" -Salida "$dir\tunica.obj"
            @('pieza ropa_superior tunica tunica.obj','salir') | & $cli "$raiz\base.obj" > "$dir\registro.log"
            if ($LASTEXITCODE -ne 0) { throw 'No se pudo registrar la túnica' }
            $nuevas = @(Get-ChildItem "$dir\piezas" -File | Where-Object { !(Test-Path -LiteralPath "$referencia\piezas\$($_.Name)") })
            if ($nuevas.Count -ne 1 -or $nuevas[0].Extension -ne '.obj') {throw 'Se esperaba un OBJ nuevo'}
            "Prenda externa registrada con nombre $($nuevas[0].Name)"
            Confirmar-EscenaDoto alias @($vrm,"$dir\tunica.obj") $dir
        }
        $estilo = $recetas[$caso].Split(',')[0]
        $receta = "cuerpo_base:vroid | ropa_superior:$superior | ropa_inferior:cargo | calzado:botas | acabado:anime | peinado:$($recetas[$caso])"
        $receta | Tee-Object -FilePath "$dir\receta.txt"
        $tiempo = [Diagnostics.Stopwatch]::StartNew()
        $salida = & $cli "$raiz\base.obj" ensamblar $receta 2>&1
        $codigo = $LASTEXITCODE
        $salida | Set-Content "$dir\ensamblaje.log" -Encoding utf8
        $salida | Select-String '^DOTO_AUDIT_JSON:|Error:'
        if ($codigo -ne 0) { throw "Ensamblaje rechazado para $caso" }
        $carpetas = @(Get-ChildItem -LiteralPath "$dir\salidas" -Directory)
        if ($carpetas.Count -ne 1) { throw 'Número de salidas incorrecto' }
        $salidaFinal = $carpetas[0].FullName
        $doc = Get-Content -LiteralPath "$salidaFinal\auditoria.json" -Raw | ConvertFrom-Json
        $s = $doc.stats
        if (!$doc.ok -or !$s.post_export -or $s.exported_garments -ne 3 -or
            $s.exported_hair_vertices -gt 15000 -or $s.hair_triangles -le 0 -or
            $s.hair_face_clipping -gt 25 -or $s.garment_body_clipping -gt 40) {
            throw "Métricas de auditoría fuera de rango para $caso"
        }
        Confirmar-EscenaDoto estilo @($salidaFinal,$estilo,$superior) $dir
        Confirmar-EscenaDoto movimiento_vroid @("$salidaFinal\personaje.glb",$vrm,"$salidaFinal\movimiento.json") $dir
        $mov = Get-Content -LiteralPath "$salidaFinal\movimiento.json" -Raw | ConvertFrom-Json
        $valores = @($mov.stats.garments_moved.PSObject.Properties.Value)
        if (!$mov.ok -or $mov.stats.hair_invalid_weights -ne 0 -or $valores.Count -ne 3 -or
            ($valores | Where-Object { $_ -ne 0 }) -or $mov.stats.hair_vertices -ne $s.exported_hair_vertices) {
            throw "Movimiento o cantidad de vértices incompatible para $caso"
        }
        "Verificado $caso en $([Math]::Round($tiempo.Elapsed.TotalSeconds,2)) s" | Tee-Object -FilePath "$dir\resultado.txt"
    }
} finally {
    Pop-Location
    $env:DOTO_BLENDER = $antes
    $env:DOTO_NUBE = $nube
}

# Ejecutar en PowerShell 7 para Windows con Blender 5.3.
param(
    [string]$SesionBase = (Join-Path $PSScriptRoot '..\sesion-v0.6.2'),
    [string]$Blender = $env:DOTO_BLENDER
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..").Path
$prueba = (Resolve-Path -LiteralPath $SesionBase).Path
if (!$Blender) { $Blender = 'blender.exe' }
$blender = (Get-Command -Name $Blender -CommandType Application).Source
$test = Join-Path $root ('target\revision-visual-' + [Guid]::NewGuid().ToString('N'))
$cli = Join-Path $root 'target\debug\doto.exe'
$vrm = Join-Path $prueba 'piezas\21c25000aec9c632.glb'
$variables = @('DOTO_NUBE','DOTO_LOCAL_URL','DOTO_LOCAL_MODEL','DOTO_BLENDER')
$anteriores = @{}
foreach ($nombre in $variables) { $anteriores[$nombre] = [Environment]::GetEnvironmentVariable($nombre) }
Push-Location -LiteralPath $root
try {
    $env:DOTO_NUBE='ninguna'
    $env:DOTO_BLENDER=$blender
    cargo build --locked --bin doto --example mock_visual
    if ($LASTEXITCODE -ne 0) { throw 'Error de compilación' }
    if (!(Test-Path -LiteralPath $vrm -PathType Leaf)) { throw 'Falta el VRoid de la sesión v0.6.2' }
    New-Item -ItemType Directory -Path $test | Out-Null
    $dir=Join-Path $test 'verificada'
    $control=Join-Path $test 'control-final'
    New-Item -Path $dir -ItemType Directory|Out-Null
    Copy-Item -LiteralPath "$prueba\doto.mem","$prueba\piezas" -Destination $dir -Recurse
    $referencia=Join-Path $prueba 'salidas\base\frente.png'
    New-Item -ItemType Directory -Path "$dir\salidas" -Force|Out-Null
    $proc=Start-Process -WindowStyle Hidden -PassThru -FilePath "$root\target\debug\examples\mock_visual.exe" -ArgumentList @(('"'+$dir+'"'),('"'+$referencia+'"'),('"'+$control+'"')) -RedirectStandardError "$test\mock.err"
    try{
     for($i=0;$i -lt 100 -and !(Test-Path -LiteralPath "$control\url.txt");$i++){Start-Sleep -Milliseconds 80}
     $env:DOTO_LOCAL_URL=[IO.File]::ReadAllText("$control\url.txt")
     $env:DOTO_LOCAL_MODEL='vision-simulada'
     $objetivo= "$referencia | violeta_prueba | Ensambla cuerpo_base:vroid | ropa_superior:chaleco | ropa_inferior:cargo | calzado:botas | acabado:anime con peinado violeta según la referencia. Deja libres los ojos."
     Set-Location -LiteralPath $dir
     foreach ($paso in 'primera','memoria') {
        $cron=[Diagnostics.Stopwatch]::StartNew()
        $salida=& $cli "$root\base.obj" razonar_visual $objetivo 2>&1
        $rc=$LASTEXITCODE
        $salida|Set-Content -LiteralPath "$control\$paso.txt" -Encoding utf8
        $salida | Select-String 'Nivel [123]|Revisiones|Revisión visual|DOTO_AUDIT_JSON'
        "$paso tiempo $($cron.Elapsed.TotalSeconds) s ($rc) peticiones $([IO.File]::ReadAllText("$control\count.txt"))" | Tee-Object -FilePath "$control\tiempos.txt" -Append
        if ($rc -ne 0 -or [IO.File]::ReadAllText("$control\count.txt") -ne "4"){throw 'Error de CLI o de solicitudes'}
        $memoria=Get-Item -LiteralPath "$dir\doto.mem"
        $contenido=[IO.File]::ReadAllText($memoria.FullName)
        if(!$contenido.Contains('peinado:largo,#503C86,0.32,0.12') -or $contenido.Contains('#382862,0.34,0.13')) { throw "Persistencia incorrecta" }
        $hash=(Get-FileHash $memoria.FullName).Hash
        $inventario=@(Get-ChildItem -LiteralPath $dir -Recurse -File |Sort-Object FullName|ForEach-Object { $_.FullName+' '+$_.LastWriteTimeUtc.Ticks+' '+(Get-FileHash -LiteralPath $_.FullName).Hash })
        if($paso -eq 'primera'){
            if(!($salida -match 'Nivel 2') -or !($salida -match 'Revisiones aprobadas 1 .*Revisiones rechazadas 1')){throw 'Nivel o revisión incorrectos'}
            $inventarioAntes=$inventario
            $primero=$hash
            $fecha=$memoria.LastWriteTimeUtc
        }else{
            if(!($salida -match 'Nivel 1') -or $hash -ne $primero -or $fecha -ne $memoria.LastWriteTimeUtc){throw "Nivel 1 alteró la memoria"}
            if((Compare-Object $inventarioAntes $inventario)){throw "El nivel 1 alteró el inventario de la sesión"}
            "Nivel 1 solo lectura. Los $($inventario.Count) archivos de la sesión conservan nombre, SHA-256 y fecha de modificación." | Tee-Object -FilePath "$control\inventario.txt"
        }
     }
    }finally{
     New-Item -Path "$control\stop" -ItemType File|Out-Null
     [void]$proc.WaitForExit(5000)
     Get-Content -LiteralPath "$control\mock.log" -Encoding utf8
    }
    if ($proc.ExitCode -ne 0){throw 'Falló el mock'}
    $aprobada=(Get-ChildItem "$dir\salidas\*\validacion-*.txt" -File).DirectoryName
    if(!$aprobada){throw "Sin carpeta aprobada"}
    foreach ($caso in 'auditoria','movimiento_vroid'){
     $opciones=@('--background','--factory-startup','--disable-autoexec','--python-exit-code','1','--python',('"'+$root+'\blender\probar_'+$caso+'.py"'),'--')
     if($caso -eq 'auditoria'){$opciones+=('"'+$aprobada+'"')}
     else{$opciones+=@(('"' +$aprobada+'\personaje.glb"'),('"'+$vrm+'"'),('"'+$control+'\movimiento.json"'))}
     $proceso=Start-Process -WindowStyle Hidden -Wait -FilePath $blender -PassThru -ArgumentList $opciones -WorkingDirectory $test -RedirectStandardOutput "$control\$caso.log" -RedirectStandardError "$control\$caso.err"
     $log=Get-Content "$control\$caso.log","$control\$caso.err" -Encoding utf8
     $log | Select-String 'Rechazo confirmado|DOTO_AUDIT_JSON|DOTO_MOTION_JSON|Error|Traceback'
     if ($proceso.ExitCode -ne 0) {throw "Falló $caso"}
     if ($caso -eq 'auditoria' -and @($log -match '^Rechazo confirmado').Count -ne 11) {throw "Faltan regresiones de auditoría"}
    }
    "Resultados de la prueba en $test"
} finally {
    Pop-Location
    foreach ($nombre in $variables) {
        [Environment]::SetEnvironmentVariable($nombre,$anteriores[$nombre])
    }
}

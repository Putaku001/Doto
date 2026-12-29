<#
.SYNOPSIS
    Lanzador todo-en-uno de Doto Core.3.9.7-lab (0% LLM | Sentidos GPU | Mente Causal | Imaginador | Motor 3D | Navegacion UI).
.DESCRIPTION
    1. Detecta automaticamente la GPU y VRAM disponible (sin iniciar llama-server ni modelos GGUF).
    2. Compila si hace falta (cargo build --release).
    3. Ejecuta auto-bootstrap de runtime/ (--setup) si faltan dependencias ligeras (ONNX DirectML, OCR, Whisper-Tiny, yt-dlp, ffmpeg).
    4. Opcionalmente abre Blender con bridge\doto_bridge.py para la rama V.Art (no bloqueante, omite con -NoBlender).
    5. Inicia target\release\doto.exe directo al prompt interactivo "doto> ".
#>
[CmdletBinding()]
param(
    [switch]$NoBlender,
    [switch]$RestartBlender,
    [switch]$Setup,
    [switch]$StudyOnly,
    [switch]$VerboseLogs,
    [int]$MaxCycles = 0,
    [string]$InitialCommand = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

function Get-GpuSummary {
    $nv = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
    if ($nv) {
        try {
            $line = (& $nv.Source --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
            if ($line) {
                $parts = $line.Split(",")
                if ($parts.Count -ge 3) {
                    return ("{0} ({1} MB VRAM total, {2} MB libre)" -f $parts[0].Trim(), $parts[1].Trim(), $parts[2].Trim())
                }
            }
        } catch {}
    }
    return "Deteccion automatica DirectML/CPU en tiempo de ejecucion"
}

function Find-BlenderExe {
    foreach ($envName in @("DOTO_BLENDER_PATH", "DOTO_BLENDER")) {
        $val = [Environment]::GetEnvironmentVariable($envName)
        if ($val -and (Test-Path -LiteralPath $val -PathType Leaf)) {
            return $val
        }
    }

    $foundation = "C:\Program Files\Blender Foundation"
    if (Test-Path -LiteralPath $foundation) {
        $found = @(Get-ChildItem -LiteralPath $foundation -Directory -ErrorAction SilentlyContinue | ForEach-Object {
            $exe = Join-Path $_.FullName "blender.exe"
            if (Test-Path -LiteralPath $exe -PathType Leaf) {
                $verNums = @([regex]::Matches($_.Name, '\d+') | ForEach-Object { [int]$_.Value })
                $major = if ($verNums.Count -ge 1) { $verNums[0] } else { 0 }
                $minor = if ($verNums.Count -ge 2) { $verNums[1] } else { 0 }
                [PSCustomObject]@{
                    Path  = $exe
                    Major = $major
                    Minor = $minor
                    Name  = $_.Name
                }
            }
        } | Sort-Object Major, Minor, Name -Descending)
        if ($found.Count -gt 0) {
            return $found[0].Path
        }
    }

    $cmd = Get-Command "blender.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Test-BridgePort {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $ar = $client.BeginConnect("127.0.0.1", 8765, $null, $null)
        $ok = $ar.AsyncWaitHandle.WaitOne(700, $false)
        if ($ok -and $client.Connected) {
            $client.EndConnect($ar)
            $client.Close()
            return $true
        }
        $client.Close()
        return $false
    } catch {
        return $false
    }
}

$exitCode = 0
$logsDir = Join-Path $RepoRoot "logs"
if (-not (Test-Path -LiteralPath $logsDir)) {
    New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
}

try {
    Write-Host "================================================================" -ForegroundColor Cyan
    Write-Host "  DOTO Core.3.9.7-lab - 0% LLM | Sentidos GPU | Imaginador | Motor 3D | Navegacion UI" -ForegroundColor Cyan
    Write-Host "================================================================" -ForegroundColor Cyan

    # 1. GPU telemetry (no llama-server, no GGUF models needed!)
    $gpuInfo = Get-GpuSummary
    Write-Host "[1/4] GPU detectada   : $gpuInfo" -ForegroundColor Green

    # 2. Build release binary cleanly if needed
    Write-Host "[2/4] Verificando compilacion Rust (cargo build --release)..." -ForegroundColor Cyan
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & cargo build --release
        $buildCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($buildCode -ne 0) {
        throw "cargo build --release fallo con codigo $buildCode."
    }

    $dotoExe = Join-Path $RepoRoot "target\release\doto.exe"
    if (-not (Test-Path -LiteralPath $dotoExe -PathType Leaf)) {
        throw "No se encontro el binario compilado en $dotoExe"
    }

    # 3. Auto-bootstrap lightweight v3.5 runtime/ if requested or manifest missing
    $manifestPath = Join-Path $RepoRoot "runtime\manifest.json"
    if ($Setup -or (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf))) {
        Write-Host "[3/4] Ejecutando auto-bootstrap de runtime v3.5 (--setup)..." -ForegroundColor Cyan
        $prevEap2 = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $dotoExe --setup
            $setupCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap2
        }
        if ($Setup) {
            exit $setupCode
        }
        if ($setupCode -ne 0) {
            Write-Host "[3/4] AVISO: Auto-bootstrap parcial (continuando en modo degradado/offline)." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[3/4] Runtime v3.5 listo (runtime\manifest.json verificado)." -ForegroundColor Green
    }

    # 4. Optional Blender IPC launch for V.Art branch (never blocks general Core v3.5 work)
    $bridgeScript = Join-Path $RepoRoot "bridge\doto_bridge.py"
    if ($NoBlender) {
        Write-Host "[4/4] Blender omitido (-NoBlender)." -ForegroundColor Yellow
    } else {
        $existingBlender = Get-Process -Name "blender" -ErrorAction SilentlyContinue
        if ($existingBlender -and $RestartBlender) {
            $existingBlender | Stop-Process -Force -ErrorAction SilentlyContinue
            Start-Sleep -Seconds 2
            $existingBlender = $null
        }
        if ($existingBlender) {
            if (Test-BridgePort) {
                Write-Host "[4/4] Blender V.Art IPC activo en 127.0.0.1:8765." -ForegroundColor Green
            } else {
                Write-Host "[4/4] Blender abierto sin puente IPC (usa -RestartBlender si deseas V.Art)." -ForegroundColor Yellow
            }
        } else {
            $blenderExe = Find-BlenderExe
            if ($blenderExe -and (Test-Path -LiteralPath $bridgeScript -PathType Leaf)) {
                Write-Host "[4/4] Iniciando Blender opcional para V.Art (IPC 127.0.0.1:8765)..." -ForegroundColor Cyan
                $null = Start-Process -FilePath $blenderExe -ArgumentList @("--python", $bridgeScript) -WindowStyle Minimized -PassThru
            } else {
                Write-Host "[4/4] Modo Core v3.5 puro (sin Blender)." -ForegroundColor Green
            }
        }
    }

    $dotoArgs = @()
    if ($StudyOnly) {
        $dotoArgs += "--solo-estudio"
    }
    if ($VerboseLogs) {
        $dotoArgs += "--verbose"
    }
    if ($MaxCycles -gt 0) {
        $dotoArgs += "--ciclos"
        $dotoArgs += "$MaxCycles"
    }
    if ($InitialCommand -and $InitialCommand.Trim() -ne "") {
        $dotoArgs += "--once"
        $dotoArgs += $InitialCommand
    }

    $prevEap3 = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if ($dotoArgs.Count -gt 0) {
            & $dotoExe @dotoArgs
        } else {
            & $dotoExe
        }
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap3
    }
}
catch {
    Write-Host ""
    Write-Host ("ERROR en doto_start.ps1: {0}" -f $_.Exception.Message) -ForegroundColor Red
    $exitCode = 1
}

exit $exitCode

#requires -Version 5.1
<#
.SYNOPSIS
    One-command ProcessGuard launcher.

.DESCRIPTION
    Ensures the backend virtual environment exists, runs the idempotent bootstrap
    (dataset, model artifacts, database seed, demo runs), then starts the FastAPI
    backend and (if present) the Vite frontend in separate processes.

.PARAMETER Force
    Regenerate the dataset and retrain models during bootstrap.

.PARAMETER SkipFrontend
    Start only the backend API.

.PARAMETER BackendPort
    Port for the FastAPI server (default 8000).

.EXAMPLE
    .\run.ps1
#>
[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipFrontend,
    [int]$BackendPort = 8000
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"
$venvPython = Join-Path $backend ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    throw ("Backend virtual environment not found at {0}.`n" -f $venvPython) +
        "Create it first:`n" +
        "  python -m venv backend\.venv`n" +
        "  backend\.venv\Scripts\python -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt"
}

Push-Location $backend
try {
    $bootstrapArgs = @("-m", "scripts.bootstrap")
    if ($Force) {
        $bootstrapArgs += "--force"
    }
    & $venvPython @bootstrapArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Bootstrap failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

$processes = @()
try {
    $backendArgs = @(
        "-m", "uvicorn", "app.main:app",
        "--host", "127.0.0.1",
        "--port", "$BackendPort"
    )
    $backendProcess = Start-Process -FilePath $venvPython -ArgumentList $backendArgs `
        -WorkingDirectory $backend -PassThru
    $processes += $backendProcess

    $healthy = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        Start-Sleep -Milliseconds 500
        try {
            $response = Invoke-WebRequest -Uri "http://127.0.0.1:$BackendPort/health" `
                -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) {
                $healthy = $true
                break
            }
        } catch {
            # Backend still starting; keep polling.
        }
    }
    if (-not $healthy) {
        throw "Backend did not become healthy at http://127.0.0.1:$BackendPort/health"
    }

    Write-Host ""
    Write-Host "ProcessGuard is running:" -ForegroundColor Green
    Write-Host "  API:  http://127.0.0.1:$BackendPort/api/overview"
    Write-Host "  Docs: http://127.0.0.1:$BackendPort/docs"

    $frontendProcess = $null
    if (-not $SkipFrontend -and (Test-Path -LiteralPath (Join-Path $frontend "package.json"))) {
        if (-not (Test-Path -LiteralPath (Join-Path $frontend "node_modules"))) {
            Push-Location $frontend
            try {
                npm install
                if ($LASTEXITCODE -ne 0) {
                    throw "npm install failed with exit code $LASTEXITCODE"
                }
            } finally {
                Pop-Location
            }
        }
        $frontendProcess = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", "dev") `
            -WorkingDirectory $frontend -PassThru
        $processes += $frontendProcess
        Write-Host "  UI:   http://localhost:5173"
    }

    Write-Host ""
    Write-Host "Press Ctrl+C to stop."
    $waitTarget = if ($frontendProcess) { $frontendProcess.Id } else { $backendProcess.Id }
    Wait-Process -Id $waitTarget
} finally {
    foreach ($process in $processes) {
        if ($process -and -not $process.HasExited) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
    }
}

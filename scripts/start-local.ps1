param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot

function Start-MeijianLocal {
    param([string]$Root = $workspace, [switch]$CheckOnly)
    $python = Join-Path $Root '.venv/Scripts/python.exe'
    $frontend = Join-Path $Root 'frontend'
    $vite = Join-Path $frontend 'node_modules/vite/bin/vite.js'
    $node = Get-Command node.exe -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $vite) -or -not $node) {
        throw 'LOCAL_DEPENDENCY_MISSING'
    }
    # Refuse every existing listener, including a previous launch; never kill/adopt it.
    $listeners = @(Get-NetTCPConnection -State Listen -ErrorAction Stop)
    if ($listeners | Where-Object { $_.LocalPort -in 8870, 5273 }) { throw 'LOCAL_PORT_IN_USE' }
    & $python -B -c 'import fastapi, uvicorn, meijian_v2' *> $null
    if ($LASTEXITCODE -ne 0) { throw 'LOCAL_DEPENDENCY_MISSING' }
    if ($CheckOnly) { Write-Output 'LOCAL_CHECK_OK'; return }

    $backendProcess = Start-Process -FilePath $python -ArgumentList '-B', '-m', 'meijian_v2' -WorkingDirectory $Root -WindowStyle Hidden -PassThru
    Write-Output ('Backend PID: ' + $backendProcess.Id)
    $frontendProcess = Start-Process -FilePath $node.Source -ArgumentList ('"' + $vite + '"'), '--host', '127.0.0.1', '--port', '5273', '--strictPort' -WorkingDirectory $frontend -WindowStyle Hidden -PassThru
    Write-Output ('Frontend PID: ' + $frontendProcess.Id)
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        if ($backendProcess.HasExited -or $frontendProcess.HasExited) { throw 'LOCAL_START_FAILED' }
        try {
            $health = Invoke-RestMethod -Uri 'http://127.0.0.1:8870/health' -TimeoutSec 1
            $page = Invoke-WebRequest -Uri 'http://127.0.0.1:5273/' -UseBasicParsing -TimeoutSec 1
            if ($health.status -eq 'ok' -and $health.version -eq '0.0.1' -and $page.StatusCode -eq 200) {
                Write-Output 'LOCAL_READY http://127.0.0.1:5273/'
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    throw 'LOCAL_START_FAILED'
}

if ($MyInvocation.InvocationName -ne '.') {
    try { Start-MeijianLocal -CheckOnly:$CheckOnly }
    catch {
        switch ($_.Exception.Message) {
            'LOCAL_DEPENDENCY_MISSING' { Write-Output 'LOCAL_DEPENDENCY_MISSING: See README setup; no dependencies were installed.' }
            'LOCAL_PORT_IN_USE' { Write-Output 'LOCAL_PORT_IN_USE: 8870 or 5273 is already in use. Open the existing app, or close its original terminal / identified process in Task Manager and retry. No process was changed.' }
            default { Write-Output 'LOCAL_START_FAILED: Check local dependencies and ports. Any printed PIDs may still be running; inspect them in Task Manager before retrying. No process was stopped.' }
        }
        exit 1
    }
}

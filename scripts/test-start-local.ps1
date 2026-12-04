$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'start-local.ps1'
if (-not (Test-Path -LiteralPath $launcher)) { throw 'Launcher is missing.' }
$tokens = $null
$parseErrors = $null
[void][System.Management.Automation.Language.Parser]::ParseFile($launcher, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count) { throw 'Launcher syntax is invalid.' }
. $launcher
$fixture = Join-Path ([IO.Path]::GetTempPath()) ('meijian-launcher-' + [guid]::NewGuid())
New-Item -ItemType Directory -Path $fixture | Out-Null
function Start-Process { throw 'TEST: launcher must not start a process here.' }
try {
    try { Start-MeijianLocal -Root $fixture -CheckOnly; throw 'TEST: missing dependency accepted.' }
    catch { if ($_.Exception.Message -ne 'LOCAL_DEPENDENCY_MISSING') { throw } }
    New-Item -ItemType Directory -Path (Join-Path $fixture '.venv/Scripts'), (Join-Path $fixture 'frontend/node_modules/vite/bin') | Out-Null
    New-Item -ItemType File -Path (Join-Path $fixture '.venv/Scripts/python.exe'), (Join-Path $fixture 'frontend/node_modules/vite/bin/vite.js') | Out-Null
    function Get-Command { [pscustomobject]@{ Source = 'node.exe' } }
    function Get-NetTCPConnection { [pscustomobject]@{ LocalPort = 8870 } }
    try { Start-MeijianLocal -Root $fixture -CheckOnly; throw 'TEST: occupied port accepted.' }
    catch { if ($_.Exception.Message -ne 'LOCAL_PORT_IN_USE') { throw } }
    function Get-NetTCPConnection { @() }
    $checked = Start-MeijianLocal -Root (Split-Path -Parent $PSScriptRoot) -CheckOnly
    if ($checked -ne 'LOCAL_CHECK_OK') { throw 'TEST: local import preflight failed.' }
    Write-Output 'PASS: syntax, missing dependencies, occupied port refusal, import preflight; no process started.'
}
finally {
    # Only remove this test's freshly created empty fixture, never workspace data.
    $resolvedFixture = [IO.Path]::GetFullPath($fixture)
    $tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
    if (-not $resolvedFixture.StartsWith($tempRoot, [StringComparison]::OrdinalIgnoreCase) -or (Split-Path -Leaf $resolvedFixture) -notlike 'meijian-launcher-*') { throw 'Unsafe test cleanup path.' }
    Remove-Item -LiteralPath $fixture -Recurse -Force
}

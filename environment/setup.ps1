param(
    [switch]$WithPose,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$projectPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$venvPath = Join-Path $projectPath '.venv'
$venvPython = Join-Path $venvPath 'Scripts/python.exe'

if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv $venvPath
    if ($LASTEXITCODE -ne 0) { throw 'Python virtual environment creation failed.' }
}

$requirementsName = if ($WithPose) { 'requirements.txt' } else { 'requirements-collect.txt' }
& $venvPython -m pip install -r (Join-Path $PSScriptRoot $requirementsName)
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

Write-Output "Environment ready: $venvPython"
Write-Output 'Edit config/collection.json gateway.port, then run collect_data.py.'

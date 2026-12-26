param(
    [switch]$Full
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $repoRoot

$requirements = Join-Path $repoRoot "requirements.txt"
$venvDir = Join-Path $repoRoot ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$stampPath = Join-Path $venvDir "posewatch-requirements.sha256"

if (-not (Test-Path $requirements)) {
    throw "requirements.txt was not found in $repoRoot"
}

if (-not (Test-Path $venvPython)) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        & $launcher.Source -3.11 -m venv $venvDir
    }
    else {
        $python = Get-Command python -ErrorAction Stop
        & $python.Source -m venv $venvDir
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        throw "Could not create the PoseWatch Python environment."
    }
}

$requirementsHash = (Get-FileHash $requirements -Algorithm SHA256).Hash
$installedHash = if (Test-Path $stampPath) {
    (Get-Content $stampPath -Raw).Trim()
}
else {
    ""
}

if ($requirementsHash -ne $installedHash) {
    Write-Host "Installing/updating PoseWatch dependencies (only required when requirements.txt changes)." -ForegroundColor Cyan
    & $venvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

    & $venvPython -m pip install -r $requirements
    if ($LASTEXITCODE -ne 0) { throw "PoseWatch dependency installation failed." }

    Set-Content -Path $stampPath -Value $requirementsHash -NoNewline
}

if ($Full) {
    Write-Host "Running locomotion and arm-clearance validation before full render..." -ForegroundColor Cyan
    & $venvPython (Join-Path $repoRoot "tools\test_locomotion_gait.py")
    if ($LASTEXITCODE -ne 0) {
        throw "Full-quality render blocked because locomotion validation failed. Use the fast preview while correcting the pose."
    }

    $env:POSEWATCH_FAST_PREVIEW = "0"
    $gifPath = Join-Path $repoRoot "captures\running-cycle-v0.29.gif"
}
else {
    $env:POSEWATCH_FAST_PREVIEW = "1"
    $gifPath = Join-Path $repoRoot "captures\running-cycle-fast-preview.gif"
}

$env:PYGAME_HIDE_SUPPORT_PROMPT = "1"
Write-Host "Rendering $(if ($Full) { 'full-quality' } else { 'fast diagnostic' }) running preview..." -ForegroundColor Cyan
& $venvPython (Join-Path $repoRoot "tools\render_running_gl_capture.py")
if ($LASTEXITCODE -ne 0) {
    throw "PoseWatch running preview failed with exit code $LASTEXITCODE."
}
if (-not (Test-Path $gifPath)) {
    throw "Renderer completed but expected GIF was not created: $gifPath"
}

Write-Host "Preview ready: $gifPath" -ForegroundColor Green
Start-Process $gifPath

@echo off
set "SELF=%~f0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:SELF); iex $t.Substring($t.LastIndexOf('#PSSTART'))"
set "RC=%ERRORLEVEL%"
rem On success the window closes by itself after a moment. With an error it stays open.
if not "%~1"=="nopause" (
    if "%RC%"=="0" (timeout /t 3 >nul) else pause
)
exit /b %RC%
#PSSTART
# Builds everything on this PC into the "out" folder. Later builds only redo what changed.
$root = Split-Path -Parent $env:SELF
Set-Location -LiteralPath $root
function Stop-Build($why) { Write-Host "BUILD FAILED: $why"; exit 1 }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = $null
if (Test-Path -LiteralPath $vswhere) {
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
}
if (-not $vs) {
    Write-Host 'The C++ build tools are missing. Install them once (several GB) with this command:'
    Write-Host 'winget install --id Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
    Stop-Build 'no C++ build tools'
}
$cmake = Join-Path $vs 'Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
if (-not (Test-Path -LiteralPath $cmake)) {
    $found = Get-Command cmake -ErrorAction SilentlyContinue
    if (-not $found) { Stop-Build 'CMake is missing. Run the command above again, or install CMake.' }
    $cmake = $found.Source
}

& $cmake -S . -B build -A x64
if ($LASTEXITCODE -ne 0) { Stop-Build 'setup step' }
& $cmake --build build --config Release --parallel
if ($LASTEXITCODE -ne 0) { Stop-Build 'compile step' }

# vkd3d-proton is downloaded once and kept.
$deps = Join-Path $root 'build\deps'
$vkd3d = Join-Path $deps 'vkd3d-proton-3.2'
if (-not (Test-Path (Join-Path $vkd3d 'x64\d3d12core.dll'))) {
    New-Item -ItemType Directory -Force $deps | Out-Null
    $archive = Join-Path $deps 'vkd3d.tar.zst'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'
    try { Invoke-WebRequest -UseBasicParsing 'https://github.com/HansKristian-Work/vkd3d-proton/releases/download/v3.2/vkd3d-proton-3.2.tar.zst' -OutFile $archive }
    catch { Stop-Build "vkd3d-proton download: $_" }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne '48c7bec7ce0846d045d97998a66a9d1a34bc7643ef6dae75a3cb81e810d08d9b') {
        Stop-Build 'the vkd3d-proton download does not match'
    }
    # Unpack with Windows tar, or 7-Zip if tar cannot read this file type.
    tar -xf $archive -C $deps
    if ($LASTEXITCODE -ne 0) {
        $zip = "$env:ProgramFiles\7-Zip\7z.exe"
        if (-not (Test-Path -LiteralPath $zip)) { Stop-Build 'cannot unpack vkd3d-proton. Install 7-Zip.' }
        & $zip x -y "-o$deps" $archive | Out-Null
        & $zip x -y "-o$deps" (Join-Path $deps 'vkd3d.tar') | Out-Null
    }
}

# DXVK gives dxgi.dll, which games need to show a picture. Also downloaded once.
$dxvk = Join-Path $deps 'dxvk-3.2.1'
if (-not (Test-Path (Join-Path $dxvk 'x64\dxgi.dll'))) {
    New-Item -ItemType Directory -Force $deps | Out-Null
    $archive = Join-Path $deps 'dxvk.tar.gz'
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ProgressPreference = 'SilentlyContinue'
    try { Invoke-WebRequest -UseBasicParsing 'https://github.com/doitsujin/dxvk/releases/download/v3.2.1/dxvk-3.2.1.tar.gz' -OutFile $archive }
    catch { Stop-Build "DXVK download: $_" }
    if ((Get-FileHash -LiteralPath $archive).Hash -ne '18798917339c189a6b310f7f72a52fb85bbffc3b2c947b7934b5d271e522405c') {
        Stop-Build 'the DXVK download does not match'
    }
    tar -xf $archive -C $deps
    if ($LASTEXITCODE -ne 0) { Stop-Build 'cannot unpack DXVK' }
}

$out = Join-Path $root 'out'
New-Item -ItemType Directory -Force (Join-Path $out 'dx12') | Out-Null
try {
    $files = 'build\Release\gtx16_layer.dll', 'build\Release\gtx16_layer.json', 'build\Release\gtx16_test.exe',
             'scripts\run_test.bat', 'scripts\run_bench.bat', 'scripts\run_dx12_test.bat', 'scripts\run_saved_test.bat', 'scripts\run_game.bat', 'scripts\run_vulkan.bat', 'scripts\PLAY.bat'
    foreach ($f in $files) { Copy-Item -LiteralPath $f -Destination $out -Force -ErrorAction Stop }
    $dx = 'build\Release\gtx16_dx12test.exe', "$vkd3d\x64\d3d12.dll", "$vkd3d\x64\d3d12core.dll", "$dxvk\x64\dxgi.dll"
    foreach ($f in $dx) { Copy-Item -LiteralPath $f -Destination (Join-Path $out 'dx12') -Force -ErrorAction Stop }
} catch { Stop-Build "copying files: $_" }
Write-Host "BUILD OK. Files are in: $out"
exit 0

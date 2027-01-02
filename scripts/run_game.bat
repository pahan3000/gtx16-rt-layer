@echo off
set "SELF=%~f0"
set "GTX16_GAME=%~1"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$t=[IO.File]::ReadAllText($env:SELF); iex $t.Substring($t.LastIndexOf('#PSSTART'))"
rem The window closes by itself, unless something went wrong.
if errorlevel 1 pause
exit /b
#PSSTART
# Starts one DirectX 12 game through vkd3d-proton and our layer, then puts the game folder back.
# run_vulkan.bat uses it too: a Vulkan game needs only the layer, so no DLLs are put next to it.
$here = Split-Path -Parent $env:SELF
function Stop-Run($why) { Write-Host "STOPPED: $why"; exit 1 }
$vulkan = $env:GTX16_VULKAN -eq '1'
$dlls = 'd3d12.dll', 'd3d12core.dll', 'dxgi.dll'
foreach ($n in $dlls) {
    if (-not $vulkan -and -not (Test-Path -LiteralPath (Join-Path (Join-Path $here 'dx12') $n))) { Stop-Run "dx12\$n is missing. Run this from the 'out' folder." }
}

# PLAY.bat: no questions. It remembers the game, or finds Gears in the Steam libraries.
$easy = $env:GTX16_EASY -eq '1'
$saved = Join-Path $here 'play_game.txt'
$game = $env:GTX16_GAME
if ($easy -and -not $game -and (Test-Path -LiteralPath $saved)) {
    $last = (Get-Content -LiteralPath $saved -TotalCount 1)
    if ($last -and (Test-Path -LiteralPath $last -PathType Leaf)) { $game = $last }
}
if ($easy -and -not $game) {
    $steam = (Get-ItemProperty 'HKCU:\Software\Valve\Steam' -ErrorAction SilentlyContinue).SteamPath
    if ($steam) {
        $libraries = @($steam)
        $list = Join-Path $steam 'steamapps\libraryfolders.vdf'
        if (Test-Path -LiteralPath $list) {
            foreach ($m in Select-String -LiteralPath $list -Pattern '"path"\s+"([^"]+)"') {
                $libraries += $m.Matches[0].Groups[1].Value.Replace('\\', '\')
            }
        }
        $game = $libraries |
            ForEach-Object { "$_\steamapps\common\GoWEDay\FairlightConcept\Binaries\Win64\GoWEDay-Steam.exe" } |
            Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    }
}
if (-not $game) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = 'Pick the game .exe'
    $dialog.Filter = 'Programs (*.exe)|*.exe'
    if ($dialog.ShowDialog() -ne 'OK') { Stop-Run 'no game picked' }
    $game = $dialog.FileName
}
if (-not (Test-Path -LiteralPath $game -PathType Leaf)) { Stop-Run "file not found: $game" }
$game = (Get-Item -LiteralPath $game).FullName
$dir = Split-Path -Parent $game
if ($easy) { Set-Content -LiteralPath $saved -Value $game }

# Anti-cheat is never bypassed. Unreal games keep the .exe 3 folders deep.
$top = $dir
if ((Split-Path -Leaf (Split-Path -Parent $dir)) -eq 'Binaries') {
    $top = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $dir))
}
$found = @(Get-ChildItem -LiteralPath $top -Recurse -Depth 4 -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match 'EasyAntiCheat|BattlEye|^BEService|start_protected_game' })
$bad = $found | Where-Object { $_.Name -match 'BattlEye|^BEService' } | Select-Object -First 1
if ($bad) { Stop-Run "this game has BattlEye ($($bad.Name)). It will not be started." }

# Easy Anti-Cheat: only for games that can officially be played without it, and only while it is not running.
$eac = $found.Count -gt 0
function Find-Eac { Get-Process | Where-Object { $_.ProcessName -match '^(EasyAntiCheat|start_protected_game)' } | Select-Object -First 1 }
if ($eac) {
    if ((Split-Path -Leaf $game) -match 'EasyAntiCheat|start_protected_game') { Stop-Run "that file starts Easy Anti-Cheat. Pick the game's own .exe." }
    if (Find-Eac) { Stop-Run 'Easy Anti-Cheat is running. Close that game first.' }
    Write-Host 'This game has Easy Anti-Cheat. Go on ONLY if its maker lets you play offline without it.'
    Write-Host 'An offline campaign alone does not mean that. A wrong guess can get your account banned.'
    # "A" is remembered for this one game; delete eac_ok.txt to be asked again.
    $agreed = Join-Path $here 'eac_ok.txt'
    if (@(Get-Content -LiteralPath $agreed -ErrorAction SilentlyContinue) -notcontains $game) {
        $answer = (Read-Host 'Type Y to go on, or A to go on and never ask again for this game (then Enter)').Trim()
        if ($answer -eq 'A') { Add-Content -LiteralPath $agreed -Value $game }
        elseif ($answer -ne 'Y' -and $answer -ne 'YES') { Stop-Run 'not confirmed' }
    }
}

# Force closes the game and everything else started from its folder, so the logs are free to zip.
function Stop-Game {
    $name = [IO.Path]::GetFileNameWithoutExtension($game)
    $running = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ProcessName -eq $name -or ($_.Path -and $_.Path.StartsWith("$top\", [StringComparison]::OrdinalIgnoreCase)) })
    if (-not $running) { return }
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    $running | Wait-Process -Timeout 20 -ErrorAction SilentlyContinue
    Write-Host 'The game was closed.'
}

# Undo our files in the game folder. Also repairs a run that was closed too early.
function Restore-Game {
    foreach ($n in $dlls) {
        $file = Join-Path $dir $n
        $backup = "$file.gtx16_backup"
        $added = "$file.gtx16_added"
        if (Test-Path -LiteralPath $added) {
            Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
            if (-not (Test-Path -LiteralPath $file)) { Remove-Item -LiteralPath $added -Force }
        }
        # Windows can hold the file for a moment after the game is closed, so try again.
        for ($try = 0; $try -lt 20 -and (Test-Path -LiteralPath $backup); $try++) {
            Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
            if (-not (Test-Path -LiteralPath $file)) { Move-Item -LiteralPath $backup -Destination $file -ErrorAction SilentlyContinue }
            if (Test-Path -LiteralPath $backup) { Start-Sleep -Milliseconds 500 }
        }
        if (Test-Path -LiteralPath $backup) { Write-Host "NOT put back yet: $file. Close the game and run this again." }
    }
}

$logs = Join-Path $here 'logs'
New-Item -ItemType Directory -Force $logs | Out-Null
Get-ChildItem -LiteralPath $logs | Remove-Item -Recurse -Force
$zip = Join-Path $here 'logs.zip'
Remove-Item -LiteralPath $zip -Force -ErrorAction SilentlyContinue

$example = if ($vulkan) { '-vulkan' } else { '-dx12' }
$options = ''
if (-not $easy) { $options = Read-Host "Extra start options, for example $example (or just press Enter)" }

$env:VK_ADD_LAYER_PATH = $here
$env:VK_INSTANCE_LAYERS = 'VK_LAYER_GTX16_rt'
$env:GTX16_LOG = Join-Path $logs 'gtx16_game_layer.log'
# Crash test: with no hits the program's scene is not traced at all.
$mode = ''
if (-not $easy) { $mode = Read-Host 'Press Enter to play, or type CRASH (play with crash tracking), OURS (our ray search, not NVIDIA''s), OLDTREE (OURS with the previous tree), FULL (also build the old scene), MISS or HIT' }
# OLDTREE: OURS with the previous way of building the tree, to compare the two.
$env:GTX16_OLD_TREE = if ($mode -eq 'OLDTREE') { '1' } else { '0' }
if ($mode -eq 'OLDTREE') { $mode = 'OURS' }
# Crash tracking costs some speed, so it is only on when asked for.
$crash = $mode -eq 'CRASH'
$env:GTX16_CRUMBS = if ($crash) { '1' } else { '0' }
$miss = $mode -eq 'MISS'
$env:GTX16_HIT = if ($mode -eq 'HIT') { '1' } else { '0' }
$env:GTX16_TRIANGLE = if ($miss) { '0' } else { '1' }
$low = $mode -ne 'OURS' -and $mode -ne 'FULL' -and $mode -ne 'HIT' -and $mode -ne 'MISS'
$env:GTX16_NO_OWN_SCENE = if ($low) { '1' } else { '0' }
# OURS: to compare speed. MISS and HIT change our own search only. NVIDIA's is off for all three.
$env:GTX16_DRIVER_RT = if ($mode -eq 'OURS' -or $mode -eq 'HIT' -or $mode -eq 'MISS') { '0' } else { '1' }
$env:GTX16_TIMES = '1'  # report GPU BVH stage timings after each submission
# DXVK shows NVIDIA cards as AMD by default, and games then pick shaders this card cannot run.
# Also with Easy Anti-Cheat: it only changes the card name that DXVK reports.
$env:DXVK_CONFIG = 'dxgi.hideNvidiaGpu = False'
$env:VKD3D_DEBUG = 'info'
# CRASH: if the card is lost, vkd3d-proton writes what the driver reports about it to vkd3d.log.
if ($crash) { $env:VKD3D_CONFIG = (@($env:VKD3D_CONFIG, 'fault') | Where-Object { $_ }) -join ',' }
$env:DXVK_LOG_PATH = $logs
$env:VKD3D_LOG_FILE = Join-Path $logs 'vkd3d.log'

# With admin rights Vulkan ignores VK_ADD_LAYER_PATH, so list the layer in the registry for now.
$key = 'HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers'
$json = Join-Path $here 'gtx16_layer.json'
$admin = $false
try { $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole('Administrators') } catch {}

$failed = 0  # 1: keep the window open
# PLAY.bat hides this window while the game runs. It comes back if something goes wrong.
$window = [IntPtr]::Zero
try {
    if ($easy) {
        $win = Add-Type -Name Window -Namespace Gtx16 -PassThru -MemberDefinition '[DllImport("kernel32.dll")] public static extern IntPtr GetConsoleWindow(); [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int how);'
        $window = $win::GetConsoleWindow()
    }
} catch {}
$began = Get-Date
try {
    Restore-Game
    foreach ($n in $dlls) {
        if ($vulkan) { break }
        $file = Join-Path $dir $n
        if (Test-Path -LiteralPath $file) { Move-Item -LiteralPath $file -Destination "$file.gtx16_backup" -ErrorAction Stop }
        else { Set-Content -LiteralPath "$file.gtx16_added" -Value 'added by run_game.bat' -ErrorAction Stop }
        Copy-Item -LiteralPath (Join-Path (Join-Path $here 'dx12') $n) -Destination $file -ErrorAction Stop
    }
    if ($admin) { reg add $key /v $json /t REG_DWORD /d 0 /f | Out-Null }
    $start = New-Object System.Diagnostics.ProcessStartInfo
    $start.FileName = $game
    $start.WorkingDirectory = $dir
    $start.Arguments = $options
    $start.UseShellExecute = $false
    [Diagnostics.Process]::Start($start) | Out-Null
    if ($window -ne [IntPtr]::Zero) { $win::ShowWindow($window, 0) | Out-Null }
    $wait = 'The game is starting. Press Enter here to FORCE CLOSE it and collect the logs (unsaved progress is lost)'
    if ($easy) { $wait = 'The game is starting. This window hides until you quit the game.' }
    if (-not $eac -and -not $easy) { Read-Host $wait | Out-Null }
    else {
        # Watch while waiting: some games restart themselves with anti-cheat.
        # PLAY.bat also ends once the game has been gone for 15 seconds (or never showed up in 90).
        $last = Get-Date
        $seen = $false
        Write-Host $wait
        while (-not ([Console]::KeyAvailable -and [Console]::ReadKey($true).Key -eq 'Enter')) {
            if ($easy) {
                $name = [IO.Path]::GetFileNameWithoutExtension($game)
                $alive = Get-Process -ErrorAction SilentlyContinue | Where-Object {
                    $_.ProcessName -eq $name -or ($_.Path -and $_.Path.StartsWith("$top\", [StringComparison]::OrdinalIgnoreCase)) }
                if ($alive) { $seen = $true; $last = Get-Date }
                elseif (((Get-Date) - $last).TotalSeconds -gt $(if ($seen) { 15 } else { 90 })) { break }
            }
            if ($eac -and (Find-Eac)) {
                Get-Process -Name ([IO.Path]::GetFileNameWithoutExtension($game)) -ErrorAction SilentlyContinue | Stop-Process -Force
                Write-Host 'STOPPED: Easy Anti-Cheat started, so the game was closed. This game cannot be used.'
                Start-Sleep -Seconds 3
                break
            }
            Start-Sleep -Milliseconds 200
        }
    }
    Stop-Game
} catch {
    $failed = 1
    Write-Host "PROBLEM: $_"
    Write-Host 'If it is about rights: right-click run_game.bat and choose "Run as administrator".'
} finally {
    if ($admin) { reg delete $key /v $json /f | Out-Null }
    try { Restore-Game } catch { $failed = 1; Write-Host "Could not put the game files back. Close the game and run this again. $_" }
}

$log = $env:GTX16_LOG
if (Test-Path -LiteralPath $log) {
    Select-String -LiteralPath $log -Pattern 'GPU:', 'faked', 'rewritten', 'not read', 'not built', 'not kept', 'scene', 'LOST', 'FAILED', 'memory:', 'crumb', 'rays \(' |
        Select-Object -Last 60 | ForEach-Object { $_.Line }
} else {
    $failed = 1
    Write-Host 'The layer was NOT loaded.'
}
"game: $(Split-Path -Leaf $game)`r`nvulkan: $vulkan`r`noptions: $options`r`nrays miss: $miss`r`nrays hit: $($mode -eq 'HIT')`r`nlow: $low`r`nmode: $mode" | Set-Content -LiteralPath (Join-Path $logs 'game.txt')
# What Windows noted about the graphics driver during this run.
$events = Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $began } -ErrorAction SilentlyContinue |
    Where-Object { $_.ProviderName -match '^(nvlddmkm|Display)$' } |
    ForEach-Object { "$($_.TimeCreated.ToString('HH:mm:ss')) $($_.ProviderName) $($_.Id): $($_.Message) $($_.Properties.Value -join ' ')" }
if (-not $events) { $events = 'no graphics driver events' }
$events | Set-Content -LiteralPath (Join-Path $logs 'windows_events.txt')
# What Windows noted about the game itself closing by error.
Get-WinEvent -FilterHashtable @{ LogName = 'Application'; Id = 1000, 1001, 1002; StartTime = $began } -ErrorAction SilentlyContinue |
    Where-Object { $_.Message -like "*$(Split-Path -Leaf $game)*" } |
    ForEach-Object { "$($_.TimeCreated.ToString('HH:mm:ss')) $($_.Message)" } |
    Set-Content -LiteralPath (Join-Path $logs 'windows_app_errors.txt')
# The game's own log and crash notes from this run (Unreal Engine games keep them in "Saved").
$number = 0
$places = foreach ($root in "$env:LOCALAPPDATA\*", $top, "$top\*") {
    "$root\Saved\Logs\*.log"
    "$root\Saved\Crashes\*\*.log"
    "$root\Saved\Crashes\*\CrashContext.runtime-xml"
}
Get-ChildItem -Path $places -File -ErrorAction SilentlyContinue |
    Where-Object { $_.LastWriteTime -ge $began } |
    ForEach-Object {
        $number++
        Get-Content -LiteralPath $_.FullName -Tail 4000 | Set-Content -LiteralPath (Join-Path $logs "game_${number}_$($_.Name)")
    }
Compress-Archive -Path (Join-Path $logs '*') -DestinationPath $zip -Force
Write-Host "Logs are in: $zip"
# Errors: a lost graphics card, a note from Windows about the driver or the game, files not put back.
$crashed = Join-Path $logs 'windows_app_errors.txt'
if ((Test-Path -LiteralPath $log) -and (Select-String -LiteralPath $log -CaseSensitive -Pattern 'LOST' -Quiet)) { $failed = 1 }
if ($events -ne 'no graphics driver events') { $failed = 1 }
if ((Test-Path -LiteralPath $crashed) -and (Get-Item -LiteralPath $crashed).Length -gt 0) { $failed = 1 }
foreach ($n in $dlls) { if (Test-Path -LiteralPath (Join-Path $dir "$n.gtx16_backup")) { $failed = 1 } }
if ($failed) {
    if ($window -ne [IntPtr]::Zero) { $win::ShowWindow($window, 5) | Out-Null }
    Write-Host 'Something went wrong. This window stays open.'
}
exit $failed

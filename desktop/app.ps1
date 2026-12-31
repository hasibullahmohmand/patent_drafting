# The desktop app: starts everything, opens its own window and stops everything when it is closed.
# Started by the shortcut that desktop/install.ps1 creates.

$root = Split-Path $PSScriptRoot -Parent
$web = Join-Path $root "apps\web"
$data = Join-Path $root ".app-data"
$python = Join-Path $root ".venv\Scripts\python.exe"
$url = "http://127.0.0.1:3000"
$status = "http://127.0.0.1:8010/api/status"
$env:PYTHONPATH = "apps/api/src"
$env:PYTHONUTF8 = "1"
$env:NEXT_TELEMETRY_DISABLED = "1"
$env:NEXT_DIST_DIR = ".next-app"
$started = @()

Set-Location $root
New-Item -ItemType Directory -Force $data | Out-Null
$Host.UI.RawUI.WindowTitle = "Patent Asistani"

function Test-Url($address) {
    try { Invoke-WebRequest $address -UseBasicParsing -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Test-Docker { docker info *> $null; return $LASTEXITCODE -eq 0 }

function Wait-Until($name, $seconds, [scriptblock]$test) {
    $end = (Get-Date).AddSeconds($seconds)
    while (-not (& $test)) {
        if ((Get-Date) -gt $end) { Stop-App "$name did not start." }
        Start-Sleep -Seconds 1
    }
}

function Stop-Started {
    foreach ($process in $script:started) { taskkill /PID $process.Id /T /F *> $null }
}

function Stop-App($message) {
    Write-Host ""
    Write-Host "STOPPED: $message" -ForegroundColor Red
    Write-Host "Details: $data"
    Stop-Started
    Read-Host "Press Enter to close"
    exit 1
}

function Start-Hidden($name, $file, $arguments, $folder) {
    $process = Start-Process $file -ArgumentList $arguments -WorkingDirectory $folder -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$data\$name.log" -RedirectStandardError "$data\$name-error.log"
    $script:started += $process
}

function Test-BuildNeeded {
    $build = Join-Path $web ".next-app\BUILD_ID"
    if (-not (Test-Path $build)) { return $true }
    $newest = Get-ChildItem (Join-Path $web "src") -Recurse -File | Sort-Object LastWriteTime | Select-Object -Last 1
    return $newest.LastWriteTime -gt (Get-Item $build).LastWriteTime
}

# Services of an earlier start can still be open. If a file changed after they started, they are
# stopped, otherwise the window would show the old program. Other programs are never touched.
function Stop-OldServices {
    $newest = Get-ChildItem "$web\src", "$root\apps\api\src", "$root\packages" -Recurse -File -Include *.py, *.ts, *.tsx, *.css, *.sql |
        Sort-Object LastWriteTime | Select-Object -Last 1
    foreach ($service in @{ Port = 8010; Text = "patent_api.main:app" }, @{ Port = 3000; Text = "next start --port 3000 --hostname 127.0.0.1" }) {
        $owners = Get-NetTCPConnection -LocalPort $service.Port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($id in $owners) {
            $process = Get-CimInstance Win32_Process -Filter "ProcessId = $id"
            if ("$($process.CommandLine)".Contains($service.Text) -and $process.CreationDate -lt $newest.LastWriteTime) {
                Write-Host "Closing the old version (port $($service.Port))"
                taskkill /PID $id /T /F *> $null
                Start-Sleep -Seconds 2
            }
        }
    }
}

# Edge can stay in the background after its window is closed, so the window itself is checked.
function Test-Window {
    $ids = Get-CimInstance Win32_Process -Filter "Name = 'msedge.exe' OR Name = 'chrome.exe'" |
        Where-Object { "$($_.CommandLine)".Contains("$data\window") } | Select-Object -ExpandProperty ProcessId
    foreach ($id in $ids) {
        $process = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($process -and $process.MainWindowHandle -ne 0) { return $true }
    }
    return $false
}

Stop-OldServices
Write-Host "Patent Asistani is starting. The first start takes a few minutes."

Write-Host "1/5 Docker"
if (-not (Test-Docker)) {
    $docker = "$env:ProgramFiles\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $docker)) { Stop-App "Docker Desktop was not found." }
    Start-Process $docker
    Wait-Until "Docker Desktop" 180 { Test-Docker }
}

Write-Host "2/5 Ollama"
if (-not (Test-Url "http://127.0.0.1:11434")) {
    $ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"
    if (-not (Test-Path $ollama)) { Stop-App "Ollama is not open. Open it and try again." }
    Start-Process $ollama -WindowStyle Hidden
    Wait-Until "Ollama" 60 { Test-Url "http://127.0.0.1:11434" }
}

Write-Host "3/5 Database"
docker compose -f deploy/compose.yaml up -d --wait *> "$data\database.log"
if ($LASTEXITCODE -ne 0) { Stop-App "The database did not start." }

Write-Host "4/5 Service"
if (-not (Test-Url $status)) {
    & $python -m patent_api.db.load data/clean_definitions.csv *> "$data\load.log"
    if ($LASTEXITCODE -ne 0) { Stop-App "The corporate definitions could not be loaded." }
    Start-Hidden "api" $python "-m uvicorn patent_api.main:app --port 8010" $root
    Wait-Until "The service" 90 { Test-Url $status }
}

Write-Host "5/5 Window"
if (-not (Test-Url $url)) {
    Push-Location $web
    if (-not (Test-Path "node_modules")) { npm install --no-audit --no-fund --cache "$root\.npm-cache" }
    if (Test-BuildNeeded) {
        node node_modules/next/dist/bin/next build *> "$data\build.log"
        if ($LASTEXITCODE -ne 0) { Pop-Location; Stop-App "The pages could not be built." }
    }
    Pop-Location
    Start-Hidden "web" "node" "node_modules/next/dist/bin/next start --port 3000 --hostname 127.0.0.1" $web
    Wait-Until "The window" 60 { Test-Url $url }
}

# Edge is part of Windows. With its own profile it is a separate window without an address bar,
# and this script can wait until exactly this window is closed.
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
    "$env:ProgramFiles\Google\Chrome\Application\chrome.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $edge) {
    Start-Process $url
    Read-Host "Patent Asistani is open in the browser. Press Enter here to stop it"
} else {
    Write-Host "Ready. This window closes together with the app." -ForegroundColor Green
    Start-Process $edge -ArgumentList "--app=$url", "--user-data-dir=`"$data\window`"", "--start-maximized", "--no-first-run"
    $seen = $false
    foreach ($second in 1..30) { if (Test-Window) { $seen = $true; break }; Start-Sleep -Seconds 1 }
    if ($seen) {
        $closed = 0  # three checks in a row, so a short moment without a window does not stop the app
        while ($closed -lt 3) { Start-Sleep -Seconds 2; if (Test-Window) { $closed = 0 } else { $closed++ } }
    } else {
        Read-Host "Press Enter here to stop Patent Asistani"
    }
}
Stop-Started

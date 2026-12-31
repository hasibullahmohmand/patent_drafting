# Starts the database, the API and the web page.
#   powershell -ExecutionPolicy Bypass -File start.ps1
# Needs: Docker Desktop and Ollama running, Node.js 18.18 or newer, and the .venv folder.

Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$env:PYTHONPATH = "apps/api/src"
$env:PYTHONUTF8 = "1"

function Stop-IfFailed($message) {
    if ($LASTEXITCODE -ne 0) { Write-Host "STOPPED: $message" -ForegroundColor Red; exit 1 }
}

Write-Host "1/4 Database"
docker compose -f deploy/compose.yaml up -d --wait
Stop-IfFailed "The database did not start. Is Docker Desktop open?"

Write-Host "2/4 Corporate definitions"
& $python -m patent_api.db.load data/clean_definitions.csv
Stop-IfFailed "The definitions could not be loaded. Is Ollama open? If the model is missing: ollama pull qwen3-embedding:4b"

Write-Host "3/4 Web packages"
if (-not (Test-Path "apps/web/node_modules")) {
    Push-Location apps/web
    npm install --no-audit --no-fund --cache "$PSScriptRoot\.npm-cache"
    $failed = $LASTEXITCODE
    Pop-Location
    if ($failed -ne 0) { Write-Host "STOPPED: npm install failed." -ForegroundColor Red; exit 1 }
}

Write-Host "4/4 API and web page (two new windows, close them to stop)"
$api = "Set-Location '$PSScriptRoot'; `$env:PYTHONPATH='apps/api/src'; `$env:PYTHONUTF8='1'; & '$python' -m uvicorn patent_api.main:app --port 8010"
$web = "Set-Location '$PSScriptRoot\apps\web'; `$env:NEXT_TELEMETRY_DISABLED='1'; npm run dev"
Start-Process powershell -ArgumentList "-NoExit", "-Command", $api
Start-Process powershell -ArgumentList "-NoExit", "-Command", $web

# Port 8010, because 8000 is often used by other projects. Wait until our own API answers.
$ready = $false
foreach ($attempt in 1..45) {
    try {
        $status = Invoke-RestMethod "http://127.0.0.1:8010/api/status" -TimeoutSec 2
        if ($status.definitions -gt 0) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 2
}
if (-not $ready) {
    Write-Host "STOPPED: The API did not start. Look at the red text in the API window." -ForegroundColor Red
    exit 1
}
Write-Host "API: $($status.definitions) definitions"
Start-Process "http://127.0.0.1:3000"
Write-Host "Ready: http://127.0.0.1:3000" -ForegroundColor Green

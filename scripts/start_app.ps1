param(
    [switch]$SkipDbStart,
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$LogDir = Join-Path $RepoRoot "storage\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$PidFile = Join-Path $RepoRoot "storage\runtime_pids.json"

if (-not $SkipDbStart) {
    Write-Host "[1/4] Ensuring PostgreSQL + pgvector container is running..."
    docker compose --env-file .env -f deploy/compose.yaml up -d db
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to start PostgreSQL container."
    }
}

Write-Host "[2/4] Applying pending SQL migrations (safe forward-only)..."
uv run --all-packages python -c "from pathlib import Path; from patent_api.config import load_database_settings; from patent_api.db.connection import connect_database; from patent_api.db.migrations import discover_migrations, run_migrations; s = load_database_settings(Path('.env'), allow_missing_env_file=True); conn = connect_database(s, autocommit=True); applied = run_migrations(conn, discover_migrations(Path('deploy/migrations'))); print('Migrations OK. Newly applied:', applied); conn.close()"
if ($LASTEXITCODE -ne 0) {
    throw "Migration check failed."
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
if (-not $env:PATENT_AUTH_MODE) {
    $env:PATENT_AUTH_MODE = "dev_single_user"
}
# The test screen explains each step from this record; it stays in the local database.
if (-not $env:PATENT_TRACING_ENABLED) {
    $env:PATENT_TRACING_ENABLED = "1"
}

Write-Host "[3/4] Starting FastAPI backend (local GPU embeddings: PATENT_EMBEDDING_MODEL in .env) and durable PostgreSQL worker..."
$apiOut = Join-Path $LogDir "api.stdout.log"
$apiErr = Join-Path $LogDir "api.stderr.log"
$apiProc = Start-Process -FilePath "uv" `
    -ArgumentList @("run", "--all-packages", "--group", "embedding", "python", "-m", "uvicorn", "patent_api.main:create_app", "--factory", "--host", "127.0.0.1", "--port", "$ApiPort") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $apiOut `
    -RedirectStandardError $apiErr `
    -PassThru `
    -WindowStyle Hidden

$workerOut = Join-Path $LogDir "worker.stdout.log"
$workerErr = Join-Path $LogDir "worker.stderr.log"
$workerProc = Start-Process -FilePath "uv" `
    -ArgumentList @("run", "--all-packages", "--group", "embedding", "python", "-m", "patent_api.worker_cli", "--poll-seconds", "1.0") `
    -WorkingDirectory $RepoRoot `
    -RedirectStandardOutput $workerOut `
    -RedirectStandardError $workerErr `
    -PassThru `
    -WindowStyle Hidden

Write-Host "[4/4] Starting Next.js frontend on http://127.0.0.1:$WebPort ..."
$webDir = Join-Path $RepoRoot "apps\web"
$webOut = Join-Path $LogDir "web.stdout.log"
$webErr = Join-Path $LogDir "web.stderr.log"
$env:NEXT_PUBLIC_API_BASE_URL = "http://127.0.0.1:$ApiPort"
$webProc = Start-Process -FilePath "cmd.exe" `
    -ArgumentList @("/c", "npm run start -- -H 127.0.0.1 -p $WebPort") `
    -WorkingDirectory $webDir `
    -RedirectStandardOutput $webOut `
    -RedirectStandardError $webErr `
    -PassThru `
    -WindowStyle Hidden

$pids = @{
    api_pid    = $apiProc.Id
    worker_pid = $workerProc.Id
    web_pid    = $webProc.Id
    api_url    = "http://127.0.0.1:$ApiPort"
    web_url    = "http://127.0.0.1:$WebPort"
    started_at = (Get-Date).ToString("o")
}
$pids | ConvertTo-Json | Set-Content -Path $PidFile -Encoding UTF8

# Wait for API /ready and Web UI
$ready = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$ApiPort/ready" -TimeoutSec 2
        if ($resp.status -eq "ready") { $ready = $true; break }
    } catch { Start-Sleep -Seconds 1 }
}
if (-not $ready) {
    throw "API did not become ready in time. Check $apiErr"
}

$webReady = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$WebPort" -UseBasicParsing -TimeoutSec 2
        if ($r.StatusCode -eq 200) { $webReady = $true; break }
    } catch { Start-Sleep -Seconds 1 }
}
if (-not $webReady) {
    throw "Web frontend did not become ready in time. Check $webErr"
}

Write-Host "Patent Drafting V1 is running!"
Write-Host "  API:      http://127.0.0.1:$ApiPort  (PID $($apiProc.Id))"
Write-Host "  Worker:   durable postgres worker     (PID $($workerProc.Id))"
Write-Host "  Frontend: http://127.0.0.1:$WebPort  (PID $($webProc.Id))"

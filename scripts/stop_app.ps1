param(
    [switch]$StopDb
)

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PidFile = Join-Path $RepoRoot "storage\runtime_pids.json"

if (Test-Path $PidFile) {
    $data = Get-Content $PidFile -Raw | ConvertFrom-Json
    foreach ($name in @("web_pid", "worker_pid", "api_pid")) {
        $pidVal = $data.$name
        if ($pidVal) {
            try {
                # Kill process tree cleanly on Windows (important for cmd.exe -> node)
                Start-Process -FilePath "taskkill" -ArgumentList @("/PID", "$pidVal", "/T", "/F") -NoNewWindow -Wait | Out-Null
                Write-Host "Stopped $name ($pidVal)"
            } catch {
                Write-Host "$name ($pidVal) already stopped."
            }
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
} else {
    Write-Host "No runtime_pids.json found."
}

if ($StopDb) {
    Set-Location $RepoRoot
    Write-Host "Stopping PostgreSQL container (volumes preserved)..."
    docker compose --env-file .env -f deploy/compose.yaml stop db
}

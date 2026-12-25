# Runs KAIRO's auto-threshold Cloudflare D1 + R2 archive and surgical prune inside SNH\archives.
# Designed for Windows Task Scheduler catch-up execution (StartWhenAvailable + RunOnlyIfNetworkAvailable).
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RootDir "Kiaro\backend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"
$ScriptPath = Join-Path $BackendDir "scripts\establish_baseline.py"
$ArchiveRoot = Join-Path $RootDir "archives"
$LogFile = Join-Path $ArchiveRoot "archive_runner.log"

New-Item -ItemType Directory -Force -Path $ArchiveRoot | Out-Null

$Stamp = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
Add-Content -Path $LogFile -Value "[$Stamp] Starting KAIRO archive --auto --prune"

Push-Location $BackendDir
try {
    $Output = & $PythonExe $ScriptPath archive --auto --prune --out $ArchiveRoot 2>&1
    $ExitCode = $LASTEXITCODE
    foreach ($Line in $Output) {
        Add-Content -Path $LogFile -Value "[$Stamp] $Line"
    }
    Add-Content -Path $LogFile -Value "[$Stamp] Finished exit_code=$ExitCode"
    exit $ExitCode
} finally {
    Pop-Location
}

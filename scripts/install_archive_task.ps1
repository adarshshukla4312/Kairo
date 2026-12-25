# Installs or removes the current-user Windows catch-up scheduled task for KAIRO D1 + R2 archiving.
param(
    [switch]$Uninstall,
    [string]$TaskName = "KAIRO-Archive-And-Prune",
    [string]$RunAt = "10:00"
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($existing) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host "Removed scheduled task '$TaskName'."
    } else {
        Write-Host "Scheduled task '$TaskName' was not found."
    }
    exit 0
}

$RunnerScript = Join-Path $PSScriptRoot "run_archive.ps1"
if (-not (Test-Path $RunnerScript)) {
    throw "Runner script not found: $RunnerScript"
}

$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$RunnerScript`""

$Trigger = New-ScheduledTaskTrigger -Daily -At $RunAt

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1)

$Principal = New-ScheduledTaskPrincipal `
    -UserId $env:USERNAME `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Checks Cloudflare D1/R2 usage and runs verified agent-readable archive + surgical prune into SNH\archives (catches up on boot/wake)." `
    -Force | Out-Null

Write-Host "Installed scheduled task '$TaskName' (daily at $RunAt, catch-up on wake/network)."

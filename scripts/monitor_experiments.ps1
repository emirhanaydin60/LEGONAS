[CmdletBinding()]
param(
    [string]$RegistryPath,
    [string]$MonitorDirectory,
    [string]$PythonExe,
    [switch]$NoNotifications
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $RegistryPath) {
    $RegistryPath = Join-Path $projectRoot "experiments\monitoring\registry.json"
}
if (-not [System.IO.Path]::IsPathRooted($RegistryPath)) {
    $RegistryPath = Join-Path $projectRoot $RegistryPath
}
$RegistryPath = [System.IO.Path]::GetFullPath($RegistryPath)
if (-not $MonitorDirectory) {
    $MonitorDirectory = Join-Path $projectRoot "experiments\monitoring"
}
if (-not [System.IO.Path]::IsPathRooted($MonitorDirectory)) {
    $MonitorDirectory = Join-Path $projectRoot $MonitorDirectory
}
$MonitorDirectory = [System.IO.Path]::GetFullPath($MonitorDirectory)

if (-not $PythonExe) {
    if ($env:CONDA_PREFIX) {
        $PythonExe = Join-Path $env:CONDA_PREFIX "python.exe"
    }
    else {
        $PythonExe = Join-Path $env:USERPROFILE "anaconda3\envs\pytorch-v1\python.exe"
    }
}
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Python executable not found: $PythonExe"
}

$monitorScript = Join-Path $PSScriptRoot "experiment_monitor.py"
$arguments = @(
    $monitorScript,
    "--registry", $RegistryPath,
    "--monitor-directory", $MonitorDirectory
)
$rawOutput = @(& $PythonExe @arguments)
if ($LASTEXITCODE -ne 0) {
    throw "Local experiment monitor failed with exit code $LASTEXITCODE"
}
if ($rawOutput.Count -eq 0) {
    throw "Local experiment monitor returned no report"
}
$report = ($rawOutput -join [Environment]::NewLine) | ConvertFrom-Json

if (-not $NoNotifications -and $report.notifications.Count -gt 0) {
    try {
        Add-Type -AssemblyName System.Windows.Forms
        Add-Type -AssemblyName System.Drawing
        foreach ($notification in $report.notifications) {
            $icon = New-Object System.Windows.Forms.NotifyIcon
            try {
                $icon.Icon = [System.Drawing.SystemIcons]::Information
                $icon.Visible = $true
                $icon.BalloonTipTitle = "LEGONAS: $($notification.event_type)"
                $icon.BalloonTipText = "$($notification.experiment_id) - $($notification.algorithm): $($notification.message)"
                $icon.ShowBalloonTip(8000)
                Start-Sleep -Seconds 2
            }
            finally {
                $icon.Dispose()
            }
        }
    }
    catch {
        Write-Warning "Windows notification unavailable; event details remain in the local monitoring log. $($_.Exception.Message)"
    }
}

$report | ConvertTo-Json -Depth 20 -Compress | Write-Output

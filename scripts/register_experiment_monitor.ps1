[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [string]$TaskName = "LEGONAS-Experiment-Monitor",
    [string]$RegistryPath,
    [string]$MonitorDirectory,
    [string]$PythonExe,
    [switch]$Replace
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
$powerShellExe = (Get-Command powershell.exe -ErrorAction Stop).Source
$monitorScript = Join-Path $PSScriptRoot "monitor_experiments.ps1"
$actionArguments = "-NoProfile -ExecutionPolicy Bypass -File `"$monitorScript`" -RegistryPath `"$RegistryPath`" -MonitorDirectory `"$MonitorDirectory`" -PythonExe `"$PythonExe`""
$action = New-ScheduledTaskAction `
    -Execute $powerShellExe `
    -Argument $actionArguments `
    -WorkingDirectory $projectRoot
$triggers = @(
    foreach ($hour in 0..23) {
        New-ScheduledTaskTrigger -Daily -At ([datetime]::Today.AddHours($hour))
    }
)
$principal = New-ScheduledTaskPrincipal `
    -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) `
    -LogonType Interactive `
    -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet `
    -MultipleInstances IgnoreNew `
    -StartWhenAvailable `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10) `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries
$task = New-ScheduledTask `
    -Action $action `
    -Trigger $triggers `
    -Principal $principal `
    -Settings $settings `
    -Description "Checks registered LEGONAS experiments locally every hour."

$existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($existing -and -not $Replace) {
    throw "Task '$TaskName' already exists. Use -Replace only if you intend to update it."
}
if ($PSCmdlet.ShouldProcess($TaskName, "Register hourly local monitor task")) {
    if ($existing) {
        Register-ScheduledTask -TaskName $TaskName -InputObject $task -Force | Out-Null
    }
    else {
        Register-ScheduledTask -TaskName $TaskName -InputObject $task | Out-Null
    }
    Get-ScheduledTask -TaskName $TaskName |
        Select-Object TaskName, State, TaskPath |
        Format-List
}
else {
    [pscustomobject]@{
        TaskName = $TaskName
        Registered = $false
        TriggerCount = $triggers.Count
        TriggerHours = (0..23 | ForEach-Object { "{0:00}:00" -f $_ }) -join ", "
        MultipleInstances = $settings.MultipleInstances
        Action = "$powerShellExe $actionArguments"
    } | ConvertTo-Json -Compress
}

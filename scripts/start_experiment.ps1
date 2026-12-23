[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [ValidateSet("evolution", "regularized_evolution", "nsga2")]
    [string]$Algorithm,
    [ValidateSet("nsga2", "uniform_random")]
    [string]$SearchStrategy = "nsga2",
    [Parameter(Mandatory = $true)]
    [long]$Seed,
    [string]$PythonExe,
    [string]$ResumeExperiment,
    [ValidateSet("windows-atomic-replace-v1")]
    [string]$RecoverySourceCompatibility,
    [string]$RunnerScript,
    [string]$RegistryPath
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
if ($RecoverySourceCompatibility -and -not $ResumeExperiment) {
    throw "-RecoverySourceCompatibility requires -ResumeExperiment."
}
if ($RecoverySourceCompatibility -and
    $Algorithm -notin @("evolution", "regularized_evolution")) {
    throw "The selected source compatibility policy is only approved for Evolution recovery."
}

$configPath = $Config
if (-not [System.IO.Path]::IsPathRooted($configPath)) {
    $configPath = Join-Path $projectRoot $configPath
}
$configPath = (Resolve-Path -LiteralPath $configPath).Path

$outputPath = $OutputDir
if (-not [System.IO.Path]::IsPathRooted($outputPath)) {
    $outputPath = Join-Path $projectRoot $outputPath
}
$outputPath = [System.IO.Path]::GetFullPath($outputPath)
$statusPath = Join-Path $outputPath "experiment_status.json"
$resumePath = $null
$previousStatus = $null
$resumeOrigin = $null
if ($ResumeExperiment) {
    $resumePath = $ResumeExperiment
    if (-not [System.IO.Path]::IsPathRooted($resumePath)) {
        $resumePath = Join-Path $projectRoot $resumePath
    }
    $resumePath = [System.IO.Path]::GetFullPath($resumePath)
    $prefix = $outputPath.TrimEnd("\") + "\"
    if (-not $resumePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Resume experiment must be inside OutputDir: $outputPath"
    }
    if (-not (Test-Path -LiteralPath (Join-Path $resumePath "experiment.json") -PathType Leaf)) {
        throw "Resume path is not a recorded experiment: $resumePath"
    }
    $recordedExperiment = Get-Content -LiteralPath (Join-Path $resumePath "experiment.json") -Raw |
        ConvertFrom-Json
    if ($recordedExperiment.status -eq "completed") {
        throw "A completed experiment cannot be resumed: $resumePath"
    }
    if (Test-Path -LiteralPath $statusPath -PathType Leaf) {
        $previousStatus = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    }
    if ($previousStatus) {
        $resumeOrigin = $previousStatus.resume_from_status
        if (-not $resumeOrigin) {
            $resumeOrigin = $previousStatus.status
        }
        $existingProcess = $null
        if ($previousStatus.python_pid) {
            $existingProcess = Get-Process -Id ([int]$previousStatus.python_pid) `
                -ErrorAction SilentlyContinue
        }
        if ($existingProcess) {
            $sameProcess = $true
            if ($previousStatus.process_start_time) {
                $expectedStart = [DateTime]::Parse(
                    [string]$previousStatus.process_start_time).ToUniversalTime()
                $actualStart = $existingProcess.StartTime.ToUniversalTime()
                $sameProcess = [math]::Abs(($actualStart - $expectedStart).TotalSeconds) -lt 2
            }
            if ($sameProcess) {
                throw "Experiment process $($previousStatus.python_pid) is still running; refusing duplicate resume."
            }
        }
        if ($previousStatus.status -in @("starting", "running") -and
            $resumeOrigin -notin @("failed", "interrupted")) {
            throw "Experiment status is still active; run monitor_experiment.ps1 and confirm interruption before resuming."
        }
    }
    else {
        $resumeOrigin = $recordedExperiment.status
    }
    if ($recordedExperiment.status -eq "running" -and
        $resumeOrigin -notin @("failed", "interrupted")) {
        throw "Experiment journal says running but no confirmed interrupted/failed runner status exists; refusing duplicate resume."
    }
}
elseif (Test-Path -LiteralPath $outputPath) {
    $existing = @(Get-ChildItem -LiteralPath $outputPath -Force)
    if ($existing.Count -gt 0) {
        throw "OutputDir is not empty; use a new directory or -ResumeExperiment: $outputPath"
    }
}

$null = New-Item -ItemType Directory -Path $outputPath -Force
$logDirectory = Join-Path $outputPath "logs"
$null = New-Item -ItemType Directory -Path $logDirectory -Force
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
$stdoutPath = Join-Path $logDirectory "runner-$stamp.stdout.log"
$stderrPath = Join-Path $logDirectory "runner-$stamp.stderr.log"
$now = [DateTime]::UtcNow.ToString("o")
$status = [ordered]@{
    experiment_id = [System.IO.Path]::GetFileName($outputPath)
    algorithm = $Algorithm
    seed = $Seed
    configuration_path = $configPath
    python_pid = $null
    process_start_time = $null
    status = "planned"
    created_at = $now
    started_at = $null
    last_status_update = $now
    current_iteration = 0
    proposal_count = 0
    unique_architecture_count = 0
    cache_hit_count = 0
    completed_run_count = 0
    failed_run_count = 0
    experiment_path = $resumePath
    output_directory = $outputPath
    registry_path = $RegistryPath
    log_files = @{
        stdout = $stdoutPath
        stderr = $stderrPath
        runner = (Join-Path $logDirectory "runner.log")
    }
    exit_code = $null
    error_details = $null
}
if ($resumePath) {
    $status.resume_from_status = $resumeOrigin
    if ($previousStatus -and $previousStatus.created_at) {
        $status.created_at = $previousStatus.created_at
    }
}

function Write-StatusAtomic {
    param([string]$Path, [object]$Value)
    $temporary = Join-Path (Split-Path -Parent $Path) (
        ".experiment_status_{0}.tmp" -f [Guid]::NewGuid().ToString("N"))
    $backup = Join-Path (Split-Path -Parent $Path) (
        ".experiment_status_{0}.bak" -f [Guid]::NewGuid().ToString("N"))
    $encoding = [System.Text.UTF8Encoding]::new($false)
    $json = ConvertTo-Json -InputObject $Value -Depth 20
    try {
        [System.IO.File]::WriteAllText($temporary, $json + [Environment]::NewLine, $encoding)
        if (Test-Path -LiteralPath $Path) {
            [System.IO.File]::Replace($temporary, $Path, $backup)
        }
        else {
            [System.IO.File]::Move($temporary, $Path)
        }
    }
    finally {
        if (Test-Path -LiteralPath $temporary) {
            Remove-Item -LiteralPath $temporary -Force
        }
        if (Test-Path -LiteralPath $backup) {
            Remove-Item -LiteralPath $backup -Force
        }
    }
}

Write-StatusAtomic -Path $statusPath -Value $status

function ConvertTo-ProcessArgument {
    param([string]$Value)
    return '"' + $Value.Replace('"', '\"') + '"'
}

if (-not $RunnerScript) {
    $runnerPath = Join-Path $PSScriptRoot "experiment_runner.py"
}
else {
    $runnerPath = $RunnerScript
    if (-not [System.IO.Path]::IsPathRooted($runnerPath)) {
        $runnerPath = Join-Path $projectRoot $runnerPath
    }
}
if (-not (Test-Path -LiteralPath $runnerPath -PathType Leaf)) {
    throw "Python runner script not found: $runnerPath"
}
$runnerPath = (Resolve-Path -LiteralPath $runnerPath).Path
$argumentValues = @(
    $runnerPath, "--config", $configPath,
    "--output-dir", $outputPath,
    "--algorithm", $Algorithm,
    "--seed", [string]$Seed,
    "--stdout-log", $stdoutPath,
    "--stderr-log", $stderrPath
)
if (-not $RunnerScript) {
    $argumentValues += @("--registry", $RegistryPath)
}
if ($resumePath) {
    $argumentValues += @("--resume-experiment", $resumePath)
}
if ($RecoverySourceCompatibility) {
    $argumentValues += @(
        "--recovery-source-compatibility", $RecoverySourceCompatibility)
}
if ($SearchStrategy -ne "nsga2") {
    $argumentValues += @("--search-strategy", $SearchStrategy)
}
$argumentLine = (($argumentValues | ForEach-Object {
    ConvertTo-ProcessArgument ([string]$_)
}) -join " ")

try {
    $launchTimer = [System.Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process `
        -FilePath $PythonExe `
        -ArgumentList $argumentLine `
        -WorkingDirectory $projectRoot `
        -RedirectStandardOutput $stdoutPath `
        -RedirectStandardError $stderrPath `
        -PassThru
    $launchTimer.Stop()
    [pscustomobject]@{
        ProcessId = $process.Id
        StartProcessMilliseconds = $launchTimer.ElapsedMilliseconds
        StartProcessReturnedAt = [DateTime]::UtcNow.ToString("o")
        Algorithm = $Algorithm
        Seed = $Seed
        StatusFile = $statusPath
        StandardOutput = $stdoutPath
        StandardError = $stderrPath
        Message = "Experiment launched independently; this command did not wait for completion."
    } | ConvertTo-Json -Compress
}
catch {
    $status.status = "failed"
    $status.last_status_update = [DateTime]::UtcNow.ToString("o")
    $status.exit_code = 1
    $status.error_details = $_.Exception.ToString()
    Write-StatusAtomic -Path $statusPath -Value $status
    throw
}

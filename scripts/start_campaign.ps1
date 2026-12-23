[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$EvolutionConfig,
    [Parameter(Mandatory = $true)]
    [string]$Nsga2Config,
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [Parameter(Mandatory = $true)]
    [long]$Seed,
    [string]$PythonExe,
    [string]$RegistryPath,
    [string]$CampaignConfig,
    [string]$LegacyNsga2Experiment,
    [string]$LegacyRecoveryCheckpoint,
    [ValidateSet("windows-atomic-replace-v1")]
    [string]$RecoverySourceCompatibility,
    [switch]$Resume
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

function Resolve-ProjectPath {
    param([string]$PathValue)
    if (-not [System.IO.Path]::IsPathRooted($PathValue)) {
        $PathValue = Join-Path $projectRoot $PathValue
    }
    return (Resolve-Path -LiteralPath $PathValue).Path
}

function Write-StatusAtomic {
    param([string]$Path, [object]$Value)
    $temporary = Join-Path (Split-Path -Parent $Path) (
        ".campaign_status_{0}.tmp" -f [Guid]::NewGuid().ToString("N"))
    $backup = Join-Path (Split-Path -Parent $Path) (
        ".campaign_status_{0}.bak" -f [Guid]::NewGuid().ToString("N"))
    $encoding = [System.Text.UTF8Encoding]::new($false)
    $json = ConvertTo-Json -InputObject $Value -Depth 20
    try {
        [System.IO.File]::WriteAllText(
            $temporary, $json + [Environment]::NewLine, $encoding)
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

$EvolutionConfig = Resolve-ProjectPath $EvolutionConfig
$Nsga2Config = Resolve-ProjectPath $Nsga2Config
if ($CampaignConfig) {
    $CampaignConfig = Resolve-ProjectPath $CampaignConfig
}
if ($LegacyNsga2Experiment) {
    $LegacyNsga2Experiment = Resolve-ProjectPath $LegacyNsga2Experiment
}
if ($LegacyRecoveryCheckpoint) {
    $LegacyRecoveryCheckpoint = Resolve-ProjectPath $LegacyRecoveryCheckpoint
}
$outputPath = $OutputDir
if (-not [System.IO.Path]::IsPathRooted($outputPath)) {
    $outputPath = Join-Path $projectRoot $outputPath
}
$outputPath = [System.IO.Path]::GetFullPath($outputPath)
if ($RecoverySourceCompatibility -and -not $Resume) {
    throw "-RecoverySourceCompatibility can only be used with -Resume."
}
if ([bool]$LegacyNsga2Experiment -ne [bool]$LegacyRecoveryCheckpoint) {
    throw "Legacy adoption requires both -LegacyNsga2Experiment and -LegacyRecoveryCheckpoint."
}
if ($LegacyNsga2Experiment) {
    $legacyRoot = Split-Path -Parent (Split-Path -Parent $LegacyNsga2Experiment)
    if (-not [string]::Equals(
        [System.IO.Path]::GetFullPath($legacyRoot).TrimEnd("\"),
        $outputPath.TrimEnd("\"),
        [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "OutputDir must be the existing legacy NSGA-II output root: $legacyRoot"
    }
    if (-not (Test-Path -LiteralPath $outputPath -PathType Container)) {
        throw "Legacy adoption cannot create a new NSGA-II output directory."
    }
}
$statusPath = Join-Path $outputPath "campaign_status.json"
if (Test-Path -LiteralPath $outputPath) {
    $existingEntries = @(Get-ChildItem -LiteralPath $outputPath -Force)
    if ($Resume) {
        if (-not (Test-Path -LiteralPath $statusPath -PathType Leaf)) {
            throw "Cannot resume without campaign_status.json: $outputPath"
        }
    }
    elseif ($existingEntries.Count -gt 0) {
        $allowed = @("campaign_status.json", "logs")
        if ($LegacyNsga2Experiment) {
            $allowed += @(".evaluation_cache", (Split-Path -Leaf (Split-Path -Parent $LegacyNsga2Experiment)))
        }
        $unexpected = @($existingEntries | Where-Object { $_.Name -notin $allowed })
        if ($unexpected.Count -gt 0) {
            throw "Campaign output directory is not isolated; use -Resume for a recorded campaign: $outputPath"
        }
        if ((Test-Path -LiteralPath $statusPath -PathType Leaf) -and
            (Get-Content -LiteralPath $statusPath -Raw |
                ConvertFrom-Json).status -ne "planned") {
            throw "Campaign output already has a recorded state; use -Resume: $outputPath"
        }
    }
}

$null = New-Item -ItemType Directory -Path $outputPath -Force
$logDirectory = Join-Path $outputPath "logs"
$null = New-Item -ItemType Directory -Path $logDirectory -Force
$stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssfffZ")
$stdoutPath = Join-Path $logDirectory "campaign-$stamp.stdout.log"
$stderrPath = Join-Path $logDirectory "campaign-$stamp.stderr.log"
$nsgaOutputPath = if ($LegacyNsga2Experiment) {
    $outputPath
}
else {
    Join-Path $outputPath "nsga2"
}
if ($Resume) {
    $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
}
else {
    $now = [DateTime]::UtcNow.ToString("o")
    $status = [ordered]@{
        campaign_id = [System.IO.Path]::GetFileName($outputPath)
        status = "planned"
        execution_order = @("nsga2", "evolution")
        seed = $Seed
        python_pid = $null
        process_start_time = $null
        controller_runs = @()
        created_at = $now
        last_status_update = $now
        output_directory = $outputPath
        current_algorithm = $null
        current_experiment_pid = $null
        logs = @{ stdout = $stdoutPath; stderr = $stderrPath }
        steps = @(
            @{
                algorithm = "nsga2"
                config = $Nsga2Config
                output_directory = $nsgaOutputPath
                status = "planned"
                launch_count = 0
                resume_count = 0
                attempt_count = 0
                experiment_path = $LegacyNsga2Experiment
                legacy_adoption = [bool]$LegacyNsga2Experiment
            },
            @{
                algorithm = "evolution"
                config = $EvolutionConfig
                output_directory = (Join-Path $outputPath "evolution")
                status = "planned"
                launch_count = 0
                resume_count = 0
                attempt_count = 0
            }
        )
        exit_code = $null
        error_details = $null
    }
    Write-StatusAtomic -Path $statusPath -Value $status
}

function ConvertTo-ProcessArgument {
    param([string]$Value)
    return '"' + $Value.Replace('"', '\"') + '"'
}

$runnerPath = Join-Path $PSScriptRoot "experiment_campaign_runner.py"
$argumentValues = @(
    $runnerPath,
    "--evolution-config", $EvolutionConfig,
    "--nsga2-config", $Nsga2Config,
    "--output-dir", $outputPath,
    "--seed", [string]$Seed,
    "--python-exe", $PythonExe,
    "--registry", $RegistryPath,
    "--stdout-log", $stdoutPath,
    "--stderr-log", $stderrPath
)
if ($CampaignConfig) {
    $argumentValues += @("--campaign-config", $CampaignConfig)
}
if ($LegacyNsga2Experiment) {
    $argumentValues += @(
        "--legacy-nsga2-experiment", $LegacyNsga2Experiment,
        "--legacy-recovery-checkpoint", $LegacyRecoveryCheckpoint
    )
}
if ($Resume) {
    $argumentValues += "--resume"
}
if ($RecoverySourceCompatibility) {
    $argumentValues += @(
        "--recovery-source-compatibility", $RecoverySourceCompatibility)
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
        Seed = $Seed
        Resume = [bool]$Resume
        StatusFile = $statusPath
        StandardOutput = $stdoutPath
        StandardError = $stderrPath
        Message = "NSGA-II then Evolution campaign launched independently; this command did not wait for completion."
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

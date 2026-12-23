[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [Parameter(Position = 0)]
    [ValidateSet(
        "status", "start", "resume", "campaign", "monitor", "history",
        "register-scheduler", "unregister-scheduler", "scheduler-status",
        "help")]
    [string]$Command = "help",
    [string]$Config,
    [string]$OutputDir,
    [ValidateSet("evolution", "regularized_evolution", "nsga2")]
    [string]$Algorithm,
    [ValidateSet("nsga2", "uniform_random")]
    [string]$SearchStrategy = "nsga2",
    [long]$Seed = 11,
    [string]$ExperimentPath,
    [ValidateSet("windows-atomic-replace-v1")]
    [string]$RecoverySourceCompatibility,
    [string]$LegacyNsga2Experiment,
    [string]$LegacyRecoveryCheckpoint,
    [string]$PythonExe,
    [string]$RegistryPath,
    [string]$MonitorDirectory,
    [string]$TaskName = "LEGONAS-Experiment-Monitor",
    [ValidateRange(1, 1000)]
    [int]$Limit = 20,
    [switch]$Resume,
    [switch]$Json
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path $PSScriptRoot).Path
$scriptsDirectory = Join-Path $projectRoot "scripts"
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

function Assert-Python {
    if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
        throw "Python executable not found: $PythonExe"
    }
}

function Get-StatusValue {
    param([object]$Value)
    if ($null -eq $Value -or [string]::IsNullOrWhiteSpace([string]$Value)) {
        return "N/A"
    }
    if ($Value -is [bool]) {
        return $Value.ToString().ToUpperInvariant()
    }
    return [string]$Value
}

function Format-Genome {
    param([object]$Genome)
    if (-not $Genome) {
        return "N/A"
    }
    $genes = @("stem", "stage1", "stage2", "stage3", "stage4")
    $parts = foreach ($gene in $genes) {
        if ($Genome.PSObject.Properties.Name -contains $gene) {
            "$gene=$($Genome.$gene)"
        }
    }
    if ($parts.Count -eq 0) {
        return "N/A"
    }
    return $parts -join ", "
}

function Format-ExperimentStatus {
    param([object]$Snapshot)
    $training = $Snapshot.active_training
    $nasEarly = $Snapshot.nas_early_stopping
    $pareto = $Snapshot.pareto
    $cnnEarly = if ($training) { $training.cnn_early_stopping } else { $null }
    $learningRate = if ($training) { $training.learning_rate } else { $null }

    Write-Output "NAS STATUS"
    Write-Output "Algorithm: $(Get-StatusValue $Snapshot.algorithm)"
    $iteration = Get-StatusValue $Snapshot.current_iteration
    if ($Snapshot.maximum_iterations) {
        $iteration = "$iteration/$($Snapshot.maximum_iterations)"
    }
    Write-Output "Current Iteration: $iteration"
    Write-Output "Proposal Count: $(Get-StatusValue $Snapshot.proposal_count)"
    Write-Output "Completed Run Count: $(Get-StatusValue $Snapshot.completed_run_count)"
    Write-Output "Running Run Count: $(Get-StatusValue $Snapshot.running_run_count)"
    Write-Output "Failed Run Count: $(Get-StatusValue $Snapshot.failed_run_count)"
    Write-Output "Unique Architecture Count: $(Get-StatusValue $Snapshot.unique_architecture_count)"
    Write-Output "Cache Hit Count: $(Get-StatusValue $Snapshot.cache_hit_count)"
    $processState = if ($Snapshot.process_alive) { "TRUE (RUNNING)" } else { "FALSE" }
    Write-Output "PID: $(Get-StatusValue $Snapshot.pid)"
    Write-Output "Process Alive: $processState"
    Write-Output "Runner Status: $(Get-StatusValue $Snapshot.runner_status)"
    Write-Output "Output Directory: $(Get-StatusValue $Snapshot.output_directory)"
    Write-Output "Journal Path: $(Get-StatusValue $Snapshot.search_journal_path)"
    if ($Snapshot.campaign) {
        Write-Output "Campaign Status: $(Get-StatusValue $Snapshot.campaign.status)"
        Write-Output "Campaign Current Algorithm: $(Get-StatusValue $Snapshot.campaign.current_algorithm)"
    }
    Write-Output ""

    Write-Output "ACTIVE CNN TRAINING"
    Write-Output "Active Run ID: $(Get-StatusValue $training.active_run_id)"
    Write-Output "Architecture: $(Format-Genome $training.genome)"
    $epochs = Get-StatusValue $training.last_logged_epoch
    if ($training.completed_epochs) {
        $epochs = Get-StatusValue $training.completed_epochs
    }
    if ($training.maximum_epochs) {
        $epochs = "$epochs/$($training.maximum_epochs)"
    }
    Write-Output "Epoch (latest record): $epochs"
    Write-Output "Last Completed Epoch: $(Get-StatusValue $training.last_completed_epoch)"
    Write-Output "Epoch Source: $(Get-StatusValue $training.epoch_progress_source)"
    Write-Output "Training Status: $(Get-StatusValue $training.training_status)"
    Write-Output ""

    Write-Output "BEST VALIDATION METRICS"
    Write-Output "Best Loss: $(Get-StatusValue $training.best_validation.loss)"
    Write-Output "Best Accuracy: $(Get-StatusValue $training.best_validation.accuracy)"
    Write-Output "Best Macro-F1: $(Get-StatusValue $training.best_validation.macro_f1)"
    Write-Output "Best Balanced Accuracy: $(Get-StatusValue $training.best_validation.balanced_accuracy)"
    Write-Output "Best Epoch: $(Get-StatusValue $training.best_validation.epoch)"
    Write-Output ""

    Write-Output "LATEST EPOCH"
    Write-Output "Epoch: $(Get-StatusValue $training.latest_epoch.epoch)"
    Write-Output "Train Loss: $(Get-StatusValue $training.latest_epoch.train_loss)"
    Write-Output "Validation Loss: $(Get-StatusValue $training.latest_epoch.validation_loss)"
    Write-Output "Train Accuracy: $(Get-StatusValue $training.latest_epoch.train_accuracy)"
    Write-Output "Validation Accuracy: $(Get-StatusValue $training.latest_epoch.validation_accuracy)"
    Write-Output "Validation Macro-F1: $(Get-StatusValue $training.latest_epoch.validation_macro_f1)"
    Write-Output "Validation Balanced Accuracy: $(Get-StatusValue $training.latest_epoch.validation_balanced_accuracy)"
    Write-Output ""

    Write-Output "CNN EARLY STOPPING"
    Write-Output "Monitor: $(Get-StatusValue $cnnEarly.monitor) / $(Get-StatusValue $cnnEarly.mode)"
    Write-Output "Patience: $(Get-StatusValue $cnnEarly.counter)/$(Get-StatusValue $cnnEarly.patience)"
    Write-Output "Best Metric: $(Get-StatusValue $cnnEarly.best_metric)"
    Write-Output "Min Delta: $(Get-StatusValue $cnnEarly.min_delta)"
    Write-Output "Status: $(Get-StatusValue $cnnEarly.status)"
    Write-Output ""

    Write-Output "LEARNING RATE"
    Write-Output "Current LR: $(Get-StatusValue $learningRate.current)"
    Write-Output "Scheduler Monitor: $(Get-StatusValue $learningRate.scheduler_monitor)"
    Write-Output "Scheduler Patience: $(Get-StatusValue $learningRate.scheduler_patience)"
    Write-Output "Scheduler Patience State: $(Get-StatusValue $learningRate.scheduler_bad_epochs)"
    Write-Output "LR Reduction Occurred: $(Get-StatusValue $learningRate.reduction_occurred)"
    Write-Output ""

    Write-Output "NAS EARLY STOPPING"
    Write-Output "Monitor: $(Get-StatusValue $nasEarly.monitor)"
    Write-Output "Patience: $(Get-StatusValue $nasEarly.patience_counter)/$(Get-StatusValue $nasEarly.patience)"
    Write-Output "Best Hypervolume: $(Get-StatusValue $nasEarly.best_hypervolume)"
    Write-Output "Best Validation Macro-F1: $(Get-StatusValue $nasEarly.best_validation_macro_f1)"
    Write-Output "Minimum Iteration: $(Get-StatusValue $nasEarly.minimum_iteration)"
    Write-Output "Maximum Iteration: $(Get-StatusValue $nasEarly.maximum_iteration)"
    Write-Output "Status: $(Get-StatusValue $nasEarly.status)"
    Write-Output ""

    Write-Output "PARETO / INDEPENDENT OPTIMA"
    Write-Output "Pareto Archive Solutions: $(Get-StatusValue $pareto.archive_size)"
    foreach ($item in @(
        @{Label = "Highest Validation Macro-F1"; Metric = $pareto.best_macro_f1},
        @{Label = "Lowest Validation Loss"; Metric = $pareto.lowest_validation_loss},
        @{Label = "Lowest Parameter Count"; Metric = $pareto.fewest_parameters},
        @{Label = "Lowest FLOPs"; Metric = $pareto.lowest_flops}
    )) {
        $metric = $item.Metric
        $metricValue = if ($metric) { $metric.value } else { $null }
        $metricRun = if ($metric) { $metric.run_id } else { $null }
        Write-Output "$($item.Label): $(Get-StatusValue $metricValue) (run $(Get-StatusValue $metricRun))"
    }
    Write-Output "Best Macro-F1 Genome: $(Format-Genome $pareto.best_macro_f1.genome)"
    Write-Output ""

    Write-Output "DATA SOURCES"
    if ($training.sources) {
        foreach ($source in $training.sources.PSObject.Properties) {
            Write-Output "$($source.Name): $($source.Value)"
        }
    }
    else {
        Write-Output "No per-run metric history or log source was available."
    }
    foreach ($issue in @($Snapshot.issues) + @($training.issues)) {
        if ($issue) {
            Write-Output "INCONSISTENCY: $issue"
        }
    }
    foreach ($note in @($training.notes)) {
        if ($note) {
            Write-Output "DATA NOTE: $note"
        }
    }
    Write-Output "NAS Early Stopping / Pareto Source: $(Get-StatusValue $Snapshot.search_journal_path)"
}

function Invoke-Status {
    Assert-Python
    $monitor = Join-Path $scriptsDirectory "experiment_monitor.py"
    $arguments = @(
        $monitor, "--status", "--registry", $RegistryPath,
        "--monitor-directory", $MonitorDirectory
    )
    if ($OutputDir) {
        $resolvedOutput = $OutputDir
        if (-not [System.IO.Path]::IsPathRooted($resolvedOutput)) {
            $resolvedOutput = Join-Path $projectRoot $resolvedOutput
        }
        $resolvedOutput = [System.IO.Path]::GetFullPath($resolvedOutput)
        $arguments += @("--output-dir", $resolvedOutput)
    }
    $jsonLines = @(& $PythonExe @arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "Status query failed with exit code $LASTEXITCODE"
    }
    if ($jsonLines.Count -eq 0) {
        throw "Status query returned no report"
    }
    if ($Json) {
        if ($jsonLines.Count -ne 1) {
            throw "JSON status mode received extra output; refusing non-JSON response."
        }
        $jsonText = [string]$jsonLines[0]
        $parsed = $jsonText | ConvertFrom-Json -ErrorAction Stop
        if ($null -eq $parsed -or $parsed -is [array]) {
            throw "JSON status mode requires one JSON object."
        }
        Write-Output $jsonText
        return
    }
    $report = ($jsonLines -join [Environment]::NewLine) | ConvertFrom-Json
    if (@($report.experiments).Count -eq 0) {
        Write-Output "No registered or discoverable experiments."
        return
    }
    foreach ($snapshot in $report.experiments) {
        Format-ExperimentStatus $snapshot
    }
}

function Invoke-History {
    Assert-Python
    $monitor = Join-Path $scriptsDirectory "experiment_monitor.py"
    & $PythonExe $monitor --history --registry $RegistryPath `
        --monitor-directory $MonitorDirectory --limit $Limit
    if ($LASTEXITCODE -ne 0) {
        throw "History query failed with exit code $LASTEXITCODE"
    }
}

function Invoke-Start {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    if ($RecoverySourceCompatibility) {
        throw "-RecoverySourceCompatibility is only valid for a resume command."
    }
    if ($SearchStrategy -eq "uniform_random" -and $Algorithm -ne "nsga2") {
        throw "-SearchStrategy uniform_random is only supported with -Algorithm nsga2."
    }
    if (-not $Config -or -not $OutputDir -or -not $Algorithm) {
        throw "start requires -Config, -OutputDir, and -Algorithm; -Seed defaults to 11."
    }
    Assert-Python
    $launcher = Join-Path $scriptsDirectory "start_experiment.ps1"
    $arguments = @(
        "-Config", $Config, "-OutputDir", $OutputDir,
        "-Algorithm", $Algorithm, "-Seed", [string]$Seed,
        "-PythonExe", $PythonExe, "-RegistryPath", $RegistryPath
    )
    if ($SearchStrategy -ne "nsga2") {
        $arguments += @("-SearchStrategy", $SearchStrategy)
    }
    if ($PSCmdlet.ShouldProcess($OutputDir, "Start independent experiment")) {
        & $launcher @arguments
    }
}

function Invoke-Resume {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    if (-not $Config -or -not $OutputDir -or -not $Algorithm -or
        -not $ExperimentPath) {
        throw "resume requires -Config, -OutputDir, -Algorithm, and -ExperimentPath."
    }
    if ($RecoverySourceCompatibility -and
        $Algorithm -notin @("evolution", "regularized_evolution")) {
        throw "The selected source compatibility policy is only approved for Evolution recovery."
    }
    if ($SearchStrategy -eq "uniform_random" -and $Algorithm -ne "nsga2") {
        throw "-SearchStrategy uniform_random is only supported with -Algorithm nsga2."
    }
    Assert-Python
    $launcher = Join-Path $scriptsDirectory "start_experiment.ps1"
    $launchParameters = @{
        Config = $Config
        OutputDir = $OutputDir
        Algorithm = $Algorithm
        Seed = $Seed
        ResumeExperiment = $ExperimentPath
        PythonExe = $PythonExe
        RegistryPath = $RegistryPath
    }
    if ($SearchStrategy -ne "nsga2") {
        $launchParameters.SearchStrategy = $SearchStrategy
    }
    if ($RecoverySourceCompatibility) {
        $launchParameters.RecoverySourceCompatibility = $RecoverySourceCompatibility
    }
    if ($PSCmdlet.ShouldProcess($ExperimentPath, "Resume experiment")) {
        & $launcher @launchParameters
    }
}

function Invoke-Campaign {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    Assert-Python
    if ($SearchStrategy -ne "nsga2") {
        throw "-SearchStrategy uniform_random is not supported for multi-algorithm campaigns."
    }
    if ($RecoverySourceCompatibility -and -not $Resume) {
        throw "-RecoverySourceCompatibility can only be used with -Resume for a campaign."
    }
    if ($Seed -ne 11) {
        throw "The configured NSGA-II-to-Evolution campaign requires seed 11."
    }
    $nsga2Config = Join-Path $projectRoot "configs\cifar10_nsga2_fullscale.yaml"
    $evolutionConfig = Join-Path $projectRoot "configs\cifar10_evolution_fullscale.yaml"
    $campaignConfig = Join-Path $projectRoot `
        "configs\cifar10_nsga2_then_evolution_campaign.yaml"
    if ([bool]$LegacyNsga2Experiment -ne [bool]$LegacyRecoveryCheckpoint) {
        throw "campaign legacy adoption requires both -LegacyNsga2Experiment and -LegacyRecoveryCheckpoint."
    }
    if ($LegacyNsga2Experiment) {
        if (-not [System.IO.Path]::IsPathRooted($LegacyNsga2Experiment)) {
            $LegacyNsga2Experiment = Join-Path $projectRoot $LegacyNsga2Experiment
        }
        $LegacyNsga2Experiment = [System.IO.Path]::GetFullPath($LegacyNsga2Experiment)
        if (-not [System.IO.Path]::IsPathRooted($LegacyRecoveryCheckpoint)) {
            $LegacyRecoveryCheckpoint = Join-Path $projectRoot $LegacyRecoveryCheckpoint
        }
        $LegacyRecoveryCheckpoint = [System.IO.Path]::GetFullPath($LegacyRecoveryCheckpoint)
        $legacyOutput = Split-Path -Parent (
            Split-Path -Parent $LegacyNsga2Experiment)
        if (-not $OutputDir) {
            $OutputDir = $legacyOutput
        }
        elseif (-not [string]::Equals(
            [System.IO.Path]::GetFullPath($OutputDir),
            [System.IO.Path]::GetFullPath($legacyOutput),
            [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "OutputDir must match the existing legacy NSGA-II output root."
        }
    }
    elseif (-not $OutputDir) {
        $OutputDir = Join-Path $projectRoot `
            "experiments\cifar10_nas_fullscale_nsga2_then_evolution_seed11"
    }
    $launcher = Join-Path $scriptsDirectory "start_campaign.ps1"
    $launchParameters = @{
        Nsga2Config = $nsga2Config
        EvolutionConfig = $evolutionConfig
        CampaignConfig = $campaignConfig
        OutputDir = $OutputDir
        Seed = $Seed
        PythonExe = $PythonExe
        RegistryPath = $RegistryPath
    }
    if ($LegacyNsga2Experiment) {
        $launchParameters.LegacyNsga2Experiment = $LegacyNsga2Experiment
        $launchParameters.LegacyRecoveryCheckpoint = $LegacyRecoveryCheckpoint
    }
    if ($Resume) {
        $launchParameters.Resume = $true
    }
    if ($RecoverySourceCompatibility) {
        $launchParameters.RecoverySourceCompatibility = $RecoverySourceCompatibility
    }
    $operation = if ($Resume) { "Resume campaign" } else { "Start NSGA-II then Evolution campaign" }
    if ($PSCmdlet.ShouldProcess($OutputDir, $operation)) {
        & $launcher @launchParameters
    }
}

function Invoke-Monitor {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    Assert-Python
    $monitor = Join-Path $scriptsDirectory "monitor_experiments.ps1"
    $arguments = @(
        "-RegistryPath", $RegistryPath,
        "-MonitorDirectory", $MonitorDirectory,
        "-PythonExe", $PythonExe
    )
    if ($PSCmdlet.ShouldProcess($RegistryPath, "Run local experiment monitor")) {
        & $monitor @arguments
    }
}

function Invoke-SchedulerRegistration {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    Assert-Python
    $registration = Join-Path $scriptsDirectory "register_experiment_monitor.ps1"
    $arguments = @(
        "-TaskName", $TaskName,
        "-RegistryPath", $RegistryPath,
        "-MonitorDirectory", $MonitorDirectory,
        "-PythonExe", $PythonExe,
        "-Replace"
    )
    if ($PSCmdlet.ShouldProcess($TaskName, "Register hourly local monitor task")) {
        & $registration @arguments
    }
}

function Invoke-SchedulerRemoval {
    [CmdletBinding(SupportsShouldProcess = $true)]
    param()
    $removal = Join-Path $scriptsDirectory "unregister_experiment_monitor.ps1"
    if ($PSCmdlet.ShouldProcess($TaskName, "Remove local monitor task")) {
        & $removal -TaskName $TaskName
    }
}

function Invoke-SchedulerStatus {
    $inspection = Join-Path $scriptsDirectory "get_experiment_monitor_task.ps1"
    & $inspection -TaskName $TaskName
}

function Write-Help {
    @"
LEGONAS experiment manager

Usage:
  .\LEGONAS_Manager.ps1 status [-OutputDir <path>]
  .\LEGONAS_Manager.ps1 status -Json [-OutputDir <path>]
  .\LEGONAS_Manager.ps1 start -Config <yaml> -OutputDir <path> -Algorithm <evolution|regularized_evolution|nsga2> [-SearchStrategy <nsga2|uniform_random>] [-Seed 11]
  .\LEGONAS_Manager.ps1 resume -Config <yaml> -OutputDir <path> -Algorithm <...> -ExperimentPath <path> [-SearchStrategy <nsga2|uniform_random>] [-Seed 11] [-RecoverySourceCompatibility windows-atomic-replace-v1]
  .\LEGONAS_Manager.ps1 campaign [-OutputDir <path>] [-Resume] [-Seed 11] [-RecoverySourceCompatibility windows-atomic-replace-v1]
  .\LEGONAS_Manager.ps1 campaign -LegacyNsga2Experiment <path> -LegacyRecoveryCheckpoint <path>
  .\LEGONAS_Manager.ps1 monitor
  .\LEGONAS_Manager.ps1 history [-Limit 20]
  .\LEGONAS_Manager.ps1 register-scheduler
  .\LEGONAS_Manager.ps1 scheduler-status
  .\LEGONAS_Manager.ps1 unregister-scheduler

The campaign uses the configured seed-11 full-scale configs in this order:
NSGA-II, then Regularized Evolution. Use -Resume after interruption.
Use -RecoverySourceCompatibility only for the approved Evolution I/O-only recovery.
Use -WhatIf to preview experiment starts or scheduler changes.
"@
}

switch ($Command) {
    "help" { Write-Help }
    "status" { Invoke-Status }
    "start" { Invoke-Start }
    "resume" { Invoke-Resume }
    "campaign" { Invoke-Campaign }
    "monitor" { Invoke-Monitor }
    "history" { Invoke-History }
    "register-scheduler" { Invoke-SchedulerRegistration }
    "unregister-scheduler" { Invoke-SchedulerRemoval }
    "scheduler-status" { Invoke-SchedulerStatus }
}

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutputDir,
    [switch]$Watch,
    [ValidateRange(1, 3600)]
    [int]$IntervalSeconds = 15,
    [ValidateRange(1, 3600)]
    [int]$StartingGraceSeconds = 60
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = Join-Path $projectRoot $OutputDir
}
$OutputDir = [System.IO.Path]::GetFullPath($OutputDir)
$statusPath = Join-Path $OutputDir "experiment_status.json"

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

function Set-StatusField {
    param([object]$Status, [string]$Name, [object]$Value)
    if ($Status.PSObject.Properties.Name -contains $Name) {
        $Status.$Name = $Value
    }
    else {
        $Status | Add-Member -NotePropertyName $Name -NotePropertyValue $Value
    }
}

function Find-ExperimentDirectory {
    param([object]$Status)
    if ($Status.experiment_path -and
        (Test-Path -LiteralPath (Join-Path $Status.experiment_path "experiment.json"))) {
        return [string]$Status.experiment_path
    }
    $experimentMatches = @()
    foreach ($study in Get-ChildItem -LiteralPath $OutputDir -Directory -Filter "study_*" -ErrorAction SilentlyContinue) {
        foreach ($experiment in Get-ChildItem -LiteralPath $study.FullName -Directory -Filter "experiment_*" -ErrorAction SilentlyContinue) {
            if (Test-Path -LiteralPath (Join-Path $experiment.FullName "experiment.json")) {
                $experimentMatches += $experiment
            }
        }
    }
    if ($experimentMatches.Count -eq 0) {
        return $null
    }
    return ($experimentMatches | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
}

function Get-Progress {
    param([string]$ExperimentDirectory)
    $progress = @{
        experiment_path = $ExperimentDirectory
        current_iteration = 0
        proposal_count = 0
        unique_architecture_count = 0
        cache_hit_count = 0
        completed_run_count = 0
        failed_run_count = 0
        search_journal_path = $null
    }
    if (-not $ExperimentDirectory) {
        return $progress
    }

    $journalPath = Join-Path $ExperimentDirectory "search_checkpoint.json"
    if (Test-Path -LiteralPath $journalPath -PathType Leaf) {
        $journal = Get-Content -LiteralPath $journalPath -Raw | ConvertFrom-Json
        $records = @($journal.records)
        $architectureIds = @($records | ForEach-Object { $_.architecture_id } |
            Where-Object { $_ } | Sort-Object -Unique)
        $progress.current_iteration = [int]$journal.completed_iterations
        $progress.proposal_count = $records.Count
        $progress.unique_architecture_count = $architectureIds.Count
        $progress.cache_hit_count = @($records | Where-Object { $_.cache_hit }).Count
        $progress.search_journal_path = $journalPath
    }

    foreach ($runFile in Get-ChildItem -LiteralPath $ExperimentDirectory -Directory -Filter "run_*" -ErrorAction SilentlyContinue) {
        $runStatusPath = Join-Path $runFile.FullName "run.json"
        if (Test-Path -LiteralPath $runStatusPath -PathType Leaf) {
            $runStatus = Get-Content -LiteralPath $runStatusPath -Raw | ConvertFrom-Json
            if ($runStatus.status -eq "completed") {
                $progress.completed_run_count++
            }
            elseif ($runStatus.status -eq "failed") {
                $progress.failed_run_count++
            }
        }
    }
    return $progress
}

function Update-ExitedProcessStatus {
    param([object]$Status)
    $experimentDirectory = Find-ExperimentDirectory $Status
    $experimentStatePath = if ($experimentDirectory) {
        Join-Path $experimentDirectory "experiment.json"
    }
    else {
        $null
    }
    $experimentState = $null
    if ($experimentStatePath -and (Test-Path -LiteralPath $experimentStatePath -PathType Leaf)) {
        $experimentState = Get-Content -LiteralPath $experimentStatePath -Raw | ConvertFrom-Json
    }

    if ($experimentState -and $experimentState.status -eq "completed") {
        Set-StatusField -Status $Status -Name "status" -Value "completed"
        Set-StatusField -Status $Status -Name "exit_code" -Value 0
    }
    elseif ($experimentState -and $experimentState.status -eq "failed") {
        Set-StatusField -Status $Status -Name "status" -Value "failed"
        if ($experimentState.error) {
            Set-StatusField -Status $Status -Name "error_details" -Value $experimentState.error
        }
    }
    elseif ($experimentState -and $experimentState.status -eq "interrupted") {
        Set-StatusField -Status $Status -Name "status" -Value "interrupted"
    }
    elseif ($experimentState) {
        Set-StatusField -Status $Status -Name "status" -Value "interrupted"
        Set-StatusField -Status $Status -Name "error_details" -Value "Runner process exited while experiment state was '$($experimentState.status)'. Resume from the latest valid search/training checkpoint."
    }
    else {
        Set-StatusField -Status $Status -Name "status" -Value "interrupted"
        Set-StatusField -Status $Status -Name "error_details" -Value "Runner process exited before an experiment journal was finalized."
    }

    $finishedAt = [DateTime]::UtcNow.ToString("o")
    Set-StatusField -Status $Status -Name "finished_at" -Value $finishedAt
    Set-StatusField -Status $Status -Name "last_status_update" -Value $finishedAt
    if ($experimentDirectory) {
        foreach ($entry in (Get-Progress $experimentDirectory).GetEnumerator()) {
            Set-StatusField -Status $Status -Name $entry.Key -Value $entry.Value
        }
    }
    Write-StatusAtomic -Path $statusPath -Value $Status
    return $Status
}

if (-not (Test-Path -LiteralPath $statusPath -PathType Leaf)) {
    throw "Experiment status file not found: $statusPath"
}

do {
    $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
    $experimentDirectory = Find-ExperimentDirectory $status
    if ($experimentDirectory) {
        $progress = Get-Progress $experimentDirectory
        foreach ($entry in $progress.GetEnumerator()) {
            Set-StatusField -Status $status -Name $entry.Key -Value $entry.Value
        }
    }

    if ($status.status -notin @("completed", "failed", "interrupted")) {
        $processRunning = $false
        if ($status.python_pid -and $status.process_start_time) {
            $process = Get-Process -Id ([int]$status.python_pid) -ErrorAction SilentlyContinue
            if ($process) {
                try {
                    $expected = [DateTime]::Parse(
                        [string]$status.process_start_time).ToUniversalTime()
                    $actual = $process.StartTime.ToUniversalTime()
                    $processRunning = [math]::Abs(($actual - $expected).TotalSeconds) -lt 2
                }
                catch {
                    $processRunning = $false
                }
            }
        }

        if (-not $processRunning -and $status.python_pid) {
            $status = Update-ExitedProcessStatus $status
        }
        elseif (-not $processRunning -and
                $status.status -in @("starting", "running") -and
                $status.last_status_update) {
            $lastUpdate = [DateTime]::Parse(
                [string]$status.last_status_update).ToUniversalTime()
            if (([DateTime]::UtcNow - $lastUpdate).TotalSeconds -ge $StartingGraceSeconds) {
                $failedAt = [DateTime]::UtcNow.ToString("o")
                Set-StatusField -Status $status -Name "status" -Value "failed"
                Set-StatusField -Status $status -Name "finished_at" -Value $failedAt
                Set-StatusField -Status $status -Name "last_status_update" -Value $failedAt
                Set-StatusField -Status $status -Name "exit_code" -Value 1
                Set-StatusField -Status $status -Name "error_details" -Value "Runner did not record a live Python PID within the startup grace period."
                Write-StatusAtomic -Path $statusPath -Value $status
            }
        }
    }

    $started = $null
    if ($status.process_start_time) {
        $started = [DateTime]::Parse([string]$status.process_start_time).ToUniversalTime()
    }
    $end = if ($status.finished_at) {
        [DateTime]::Parse([string]$status.finished_at).ToUniversalTime()
    }
    else {
        [DateTime]::UtcNow
    }
    $runtime = if ($started) { [math]::Max(0, ($end - $started).TotalSeconds) } else { $null }
    [pscustomobject]@{
        ExperimentId = $status.experiment_id
        Algorithm = $status.algorithm
        Seed = $status.seed
        Status = $status.status
        PythonPid = $status.python_pid
        RuntimeSeconds = if ($null -ne $runtime) { [math]::Round($runtime, 1) } else { $null }
        Iteration = $status.current_iteration
        Proposals = $status.proposal_count
        UniqueArchitectures = $status.unique_architecture_count
        CompletedRuns = $status.completed_run_count
        FailedRuns = $status.failed_run_count
        OutputDirectory = $status.output_directory
        SearchJournal = $status.search_journal_path
        ExitCode = $status.exit_code
        Error = $status.error_details
    } | Format-List | Out-String | Write-Output

    if (-not $Watch -or $status.status -in @("completed", "failed", "interrupted")) {
        break
    }
    Start-Sleep -Seconds $IntervalSeconds
} while ($true)

[CmdletBinding()]
param(
    [string]$TaskName = "LEGONAS-Experiment-Monitor"
)

$ErrorActionPreference = "Stop"
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Output "Task '$TaskName' is not registered."
    return
}
$taskInfo = Get-ScheduledTaskInfo -TaskName $TaskName
[pscustomobject]@{
    TaskName = $task.TaskName
    State = $task.State
    LastRunTime = $taskInfo.LastRunTime
    LastTaskResult = $taskInfo.LastTaskResult
    NextRunTime = $taskInfo.NextRunTime
    Action = ($task.Actions | ForEach-Object {
        "$($_.Execute) $($_.Arguments)"
    }) -join "; "
    Triggers = ($task.Triggers | ForEach-Object {
        "Daily at $([DateTime]::Parse($_.StartBoundary).ToString('HH:mm'))"
    } | Sort-Object -Unique) -join "; "
} | Format-List

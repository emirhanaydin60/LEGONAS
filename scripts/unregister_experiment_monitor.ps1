[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [string]$TaskName = "LEGONAS-Experiment-Monitor"
)

$ErrorActionPreference = "Stop"
$task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if (-not $task) {
    Write-Output "Task '$TaskName' is not registered."
    return
}
if ($PSCmdlet.ShouldProcess($TaskName, "Remove local monitor task")) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Task '$TaskName' was removed."
}
else {
    Write-Output "Task '$TaskName' would be removed."
}

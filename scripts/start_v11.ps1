# Start the LEGONAS v1.1 queue as a detached background process.
# Example: .\scripts\start_v11.ps1 -WaitPid 20260     (starts when PID 20260 exits)
#          .\scripts\start_v11.ps1 -Phases A,B
param(
    [int]$WaitPid = 0,
    [string[]]$Phases = @(),
    [string]$PythonExe = "$env:USERPROFILE\anaconda3\envs\pytorch-v1\python.exe"
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$out = Join-Path $repo "experiments\v11"
New-Item -ItemType Directory -Force $out | Out-Null
$argsList = @("scripts\v11_queue.py", "--queue", "configs\v11\queue.yaml")
if ($WaitPid -gt 0) { $argsList += @("--wait-pid", "$WaitPid", "--wait-gpu-idle") }
if ($Phases.Count -gt 0) { $argsList += "--phases"; $argsList += $Phases }
$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$p = Start-Process -FilePath $PythonExe -ArgumentList $argsList -WorkingDirectory $repo `
    -RedirectStandardOutput (Join-Path $out "queue-$stamp.stdout.log") `
    -RedirectStandardError (Join-Path $out "queue-$stamp.stderr.log") `
    -WindowStyle Hidden -PassThru
$p.Id | Out-File (Join-Path $out "queue.pid") -Encoding ascii
Write-Output "LEGONAS v1.1 queue started, PID $($p.Id). Status: experiments\v11\status.json"

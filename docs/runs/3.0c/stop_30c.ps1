# Stop duel_gru_3_0c on the owner's word only (CLAUDE.md rule 3): the trainer, the watcher, the ramp and the self-play logger (each matched by its own
# command line); keep/policy_end_30c.pt + opt_end_30c.pt from the last save (policy.pt is written every 10 updates); PLAYED.md (played_30c.py).
# The run's own stop (120 updates or 14 hours) needs none of this: the trainer saves and exits, the ramp keeps the end and writes PLAYED.md.
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$SR = Join-Path $ROOT "data\sim_runs"
$RUN = "duel_gru_3_0c"
$R1 = Join-Path $SR $RUN
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$LOG = Join-Path $HERE "stop.log"
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }

$targets = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and (
        ($_.CommandLine -like "*duel_gru_3_0c*") -or
        ($_.CommandLine -like "*ramp_30c.py*") -or
        (($_.CommandLine -like "*selfplay_log.py*" -or $_.CommandLine -like "*selfplay_loop.py*" -or $_.CommandLine -like "*ws_eval.py*") -and $_.CommandLine -like "*3_0c*")
    )
}
foreach ($p in $targets) {
    Log ("Stopping PID=" + $p.ProcessId + " (" + $p.Name + "): " + ($p.CommandLine.Substring(0, [math]::Min(120, $p.CommandLine.Length))))
    cmd.exe /c ("taskkill /T /F /PID " + $p.ProcessId + " >nul 2>&1")
}
Start-Sleep 2

$POL = Join-Path $R1 "policy.pt"
$OPT = Join-Path $R1 "opt.pt"
$KEEP = Join-Path $R1 "keep"
$MET = Join-Path $R1 "metrics.jsonl"
$n = if (Test-Path $MET) { (Get-Content $MET | Where-Object { $_.Trim() -ne "" } | Measure-Object).Count } else { 0 }
New-Item -ItemType Directory -Force $KEEP | Out-Null
Copy-Item -Force $POL (Join-Path $KEEP "policy_end_30c.pt")
Copy-Item -Force $OPT (Join-Path $KEEP "opt_end_30c.pt")
if ($n -gt 0 -and -not (Test-Path (Join-Path $KEEP ("policy_u" + $n + ".pt")))) {
    Copy-Item -Force $POL (Join-Path $KEEP ("policy_u" + $n + ".pt"))
    Copy-Item -Force $OPT (Join-Path $KEEP ("opt_u" + $n + ".pt"))
}
$RUNLOG = Join-Path $SR ($RUN + ".log")
$tailLine = if (Test-Path $RUNLOG) { (Get-Content $RUNLOG -Tail 5 | Where-Object { $_.Trim() -ne "" } | Select-Object -Last 1) } else { "" }
if ($tailLine -notmatch "^exit\s+") {
    Add-Content -Path $RUNLOG -Value ("exit 0 (stopped by owner at update " + $n + " on " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + ")")
}
& $PY (Join-Path $HERE "played_30c.py") $R1 | ForEach-Object { Log ("PLAYED.md: " + $_) }
$rem = Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like "*duel_gru_3_0c*" }
Log ("Stopped duel_gru_3_0c at update " + $n + "; saved keep/policy_end_30c.pt + opt_end_30c.pt; remaining matching procs=" + ($rem | Measure-Object).Count)

# Cleanly stop duel_gru_2_4b on owner's word (2026-11-30 07:10) and save keep/policy_end_24b.pt + opt_end_24b.pt.
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$SR = Join-Path $ROOT "data\sim_runs"
$RUN = "duel_gru_2_4b"
$R1 = Join-Path $SR $RUN
$LOG = Join-Path $HERE "stop.log"
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }

$targets = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -like "*duel_gru_2_4b*" -and (
        $_.CommandLine -like "*train_duel_rnn*" -or
        $_.CommandLine -like "*train.cmd*" -or
        $_.CommandLine -like "*watch.py*" -or
        $_.CommandLine -like "*ramp_24b.py*" -or
        $_.CommandLine -like "*selfplay_loop.py*" -or
        $_.CommandLine -like "*duel_eval.py*" -or
        $_.CommandLine -like "*run_watch.cmd*" -or
        $_.CommandLine -like "*run_ramp.cmd*" -or
        $_.CommandLine -like "*run_selfplay.cmd*"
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
$n = (Get-Content $MET | Where-Object { $_.Trim() -ne "" } | Measure-Object).Count
Copy-Item -Force $POL (Join-Path $KEEP "policy_end_24b.pt")
Copy-Item -Force $OPT (Join-Path $KEEP "opt_end_24b.pt")
if (-not (Test-Path (Join-Path $KEEP ("policy_u" + $n + ".pt")))) {
    Copy-Item -Force $POL (Join-Path $KEEP ("policy_u" + $n + ".pt"))
    Copy-Item -Force $OPT (Join-Path $KEEP ("opt_u" + $n + ".pt"))
}
Add-Content -Path (Join-Path $SR ($RUN + ".log")) -Value ("exit 0 (stopped by owner at update " + $n + " on " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + ")")
$rem = Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and $_.CommandLine -like "*duel_gru_2_4b*" }
Log ("Stopped duel_gru_2_4b at update " + $n + "; saved keep/policy_end_24b.pt + opt_end_24b.pt; remaining matching procs=" + ($rem | Measure-Object).Count)

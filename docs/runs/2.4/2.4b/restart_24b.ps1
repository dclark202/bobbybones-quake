# Restart 2.4b from clean u3 save after fixing train_duel_rnn.py B_VIA* CPU-vs-CUDA indexing bug (CLAUDE.md Rule 2).
# Usage: powershell -ExecutionPolicy Bypass -File docs\runs\2.4\2.4b\restart_24b.ps1
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$E22 = Join-Path $ROOT "docs\runs\2.2\2.2e"
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$SR = Join-Path $ROOT "data\sim_runs"
$RUN = "duel_gru_2_4b"
$R1 = Join-Path $SR $RUN
$R0 = Join-Path $SR "duel_gru_2_2e"
$FROM = Join-Path $R0 "keep\policy_end_22e.pt"
$LOG = Join-Path $HERE "start.log"
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }

if ((Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*train_duel_rnn*duel_gru_2_4b*" } | Measure-Object).Count -gt 0) {
    Log "duel_gru_2_4b trainer is already running: aborting restart"
    exit 1
}

Log "Step 1: Running CUDA + overlap + learn-nosync + onet.via verification (cuda_check_24b.py)..."
& $PY (Join-Path $HERE "cuda_check_24b.py") | ForEach-Object { Log ("cuda_check: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "CUDA CHECK FAILED: not restarting"; exit 1 }

Log "Step 2: Stopping stalled u3 helper processes for duel_gru_2_4b..."
$oldProcs = Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -like "*duel_gru_2_4b*" -and (
        $_.CommandLine -like "*watch.py*" -or
        $_.CommandLine -like "*ramp_24b.py*" -or
        $_.CommandLine -like "*selfplay_loop.py*" -or
        $_.CommandLine -like "*duel_eval.py*" -or
        $_.CommandLine -like "*run_watch.cmd*" -or
        $_.CommandLine -like "*run_ramp.cmd*" -or
        $_.CommandLine -like "*run_selfplay.cmd*"
    )
}
foreach ($p in $oldProcs) {
    Log ("Stopping old helper tree PID=" + $p.ProcessId + " (" + $p.Name + ")")
    cmd.exe /c ("taskkill /T /F /PID " + $p.ProcessId + " >nul 2>&1")
}
Start-Sleep 2

$K = Join-Path $R1 "keep"
if (Test-Path (Join-Path $K "policy_end_24b.pt")) {
    Move-Item -Force (Join-Path $K "policy_end_24b.pt") (Join-Path $K "policy_crash1_u3_24b.pt")
}
if (Test-Path (Join-Path $K "opt_end_24b.pt")) {
    Move-Item -Force (Join-Path $K "opt_end_24b.pt") (Join-Path $K "opt_crash1_u3_24b.pt")
}

$targetEnd = (Get-Date).Date.AddDays(1).AddHours(7).AddMinutes(38)
if ((Get-Date).Hour -lt 7) { $targetEnd = (Get-Date).Date.AddHours(7).AddMinutes(38) }
$remMin = [math]::Max(120, [int][math]::Round(($targetEnd - (Get-Date)).TotalMinutes))
Log ("Step 3: Regenerating train.cmd with remaining --minutes " + $remMin + " (target end " + $targetEnd.ToString("yyyy-MM-dd HH:mm") + ")...")
& $PY (Join-Path $HERE "make_files.py") $remMin 1000 --win-scale-items 1.15 --win-scale-fight 1.15 | ForEach-Object { Log ("train.cmd: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed: not restarting"; exit 1 }

$CMD = Join-Path $HERE "train.cmd"
$ALLOW = "--run,--minutes,--max-updates,--win-scale-items,--win-scale-fight,--h2-choice-warm,--lev-from,--h2-wadd,--fgt-gate,--intent-seek,--aux-heads,--via24,--via-g,--via-base,--value-parts,--w24,--w24-in,--legs-look-fade,--legs-yaw,--h2-cpay,--h2-hscale,--clean-fade,--wpn-med-w,--wpn-med-lam,--space-read,--readouts24,AUTO_HOP,KEY_RATE,WALK_NO_JUMP,RDRILL_P,NOWAY_MAX,WKEY_FREE,W24_FEAT,NEAR23,VIA24,PICK23,WAY23,SMALL_W,EASY_LOG,STUCK_LOG,SPACE_TRUTH"
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E22 "train.cmd") "--allow=$ALLOW" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against 2.2e command): not restarting"; exit 1 }
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ck $FROM "--allow=AUTO_HOP,KEY_RATE,WALK_NO_JUMP,RDRILL_P,NOWAY_MAX,WKEY_FREE,W24_FEAT,NEAR23,VIA24,EASY_LOG,STUCK_LOG" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against policy_end_22e.pt): not restarting"; exit 1 }

$WD = Join-Path $R1 "watch"
$rCmd = Join-Path $WD "run_ramp.cmd"
$rText = Get-Content $rCmd -Raw
if ($rText -notmatch "--resume") {
    $rText = $rText -replace "ramp_24b\.py`" duel_gru_2_4b", "ramp_24b.py`" duel_gru_2_4b --resume"
    Set-Content -Path $rCmd -Value $rText -Encoding Ascii -NoNewline
}

$ST = Join-Path $R1 "live_status.json"
if (Test-Path $ST) {
    Move-Item -Force $ST (Join-Path $R1 "live_status_pre_restart.json")
}

$TRLOG = Join-Path $SR ($RUN + ".log")
Add-Content -Path $TRLOG -Value ("=== RESTART from u3 at " + (Get-Date -Format "yyyy-MM-dd HH:mm:ss") + " after VIA_G CUDA indexing fix (--minutes " + $remMin + ") ===")

function SpawnDetached([string]$cmdLine, [string]$workDir) {
    $si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmdLine
        CurrentDirectory = $workDir
        ProcessStartupInformation = $si
    }
    if ($res.ReturnValue -ne 0) { throw "Win32_Process.Create failed ($($res.ReturnValue)) for: $cmdLine" }
    return [int]$res.ProcessId
}

$tPid = SpawnDetached ("cmd.exe /c `"" + $CMD + "`"") $ROOT
$T0 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Log ("RESUMED TRAINER STARTED (detached WMI) at " + $T0 + ": cmd " + $tPid)
$tStart = Get-Date
while (-not (Test-Path $ST) -and ((Get-Date) - $tStart).TotalMinutes -lt 10) {
    $alive = Get-Process -Id $tPid -ErrorAction SilentlyContinue
    if (-not $alive) { break }
    Start-Sleep 3
}
$st = if (Test-Path $ST) { Get-Content $ST -Raw | ConvertFrom-Json } else { $null }
if ($null -eq $st -or $st.status -ne "applied") {
    Log ("RESUMED TRAINER DID NOT APPLY live.json (" + $(if ($null -eq $st) { "trainer exited or timed out" } else { $st.reason }) + "): helpers not started")
    exit 1
}
Log ("live.json applied on resume (" + $st.time + ")")

$wPid = SpawnDetached ("cmd.exe /c `"" + (Join-Path $WD "run_watch.cmd") + "`"") $ROOT
$rPid = SpawnDetached ("cmd.exe /c `"" + $rCmd + "`"") $ROOT
$sPid = SpawnDetached ("cmd.exe /c `"" + (Join-Path $WD "run_selfplay.cmd") + "`"") $ROOT
Log ("RESTARTED FROM u3 AT " + $T0 + " (--minutes " + $remMin + ") | trainer=" + $tPid + " | watcher=" + $wPid + " | ramp=" + $rPid + " | selfplay=" + $sPid)
exit 0

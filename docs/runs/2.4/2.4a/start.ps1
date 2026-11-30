# 2.4a (docs/runs/2.4/2.4a/CARD.md & SPEC.md). Run from checkout holding data\.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File docs\runs\2.4\2.4a\start.ps1 [-Minutes 1080] [-Updates 1000] [-DryRun]
param([int]$Minutes = 1080, [int]$Updates = 1000, [switch]$DryRun, [string]$DryRunTag = "")
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$E22 = Join-Path $ROOT "docs\runs\2.2\2.2e"
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$SR = Join-Path $ROOT "data\sim_runs"
$R0 = Join-Path $SR "duel_gru_2_2e"
$RUN = if ($DryRun) { "scratch_24a_dryrun" + $DryRunTag } else { "duel_gru_2_4a" }
$R1 = Join-Path $SR $RUN
$LOG = Join-Path $HERE $(if ($DryRun) { "start_dryrun.log" } else { "start.log" })
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }

if ($Minutes -le 60) { Log "-Minutes $Minutes (over 60 needed): not started"; exit 1 }
if (-not (Test-Path (Join-Path $ROOT "data"))) { Log "NO data FOLDER IN ${ROOT}: not started"; exit 1 }
if (-not $DryRun -and (Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*train_duel_rnn*" } | Measure-Object).Count -gt 0) { Log "A TRAINER IS RUNNING: not started"; exit 1 }

$FROM = Join-Path $R0 "keep\policy_end_22e.pt"; $OPT = Join-Path $R0 "keep\opt_end_22e.pt"
$C21D = Join-Path $SR "duel_gru_2_1d\keep\policy_end_21d.pt"
$JUDGE = Join-Path $SR "judge\judge_v060_wpn.npz"
$ITEMS = Join-Path $ROOT "docs\runs\2.2\2.2b\items_22b.json"
$WS = Join-Path $HERE "win_scale_24a.json"
$LIVE0 = Join-Path $R0 "live.json"; $LSE = Join-Path $R0 "live_settings.env"
foreach ($p in @($FROM, $OPT, $C21D, $JUDGE, $ITEMS, $WS, $LIVE0, $LSE, (Join-Path $HERE "start_values.py"), (Join-Path $E22 "train.cmd"))) {
    if (-not (Test-Path $p)) { Log "MISSING ${p}: not started"; exit 1 }
}
if ((Test-Path (Join-Path $R1 "policy.pt")) -and (Test-Path (Join-Path $R1 "metrics.jsonl"))) { Log "$R1 already has a policy.pt and metrics.jsonl: not started"; exit 1 }

# win_scale_24a.json check (Rule 14: >= flat pay and k_items, k_fight >= 1.15)
$wsTmp = Join-Path $env:TEMP ("ws_chk_24a_" + $PID + ".py")
@'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
assert d["k_items"] >= 1.15 and d["k_fight"] >= 1.15
print("{:.4g} {:.4g}".format(d["k_items"], d["k_fight"]))
'@ | Set-Content -Path $wsTmp -Encoding Ascii
$ki = & $PY $wsTmp $WS
Remove-Item $wsTmp -ErrorAction SilentlyContinue
if ($LASTEXITCODE -ne 0) { Log "win_scale_24a.json invalid or k_fight < 1.15: not started"; exit 1 }
$KI, $KF = $ki.Trim().Split(" ")

& $PY (Join-Path $HERE "make_files.py") $Minutes $Updates --win-scale-items $KI --win-scale-fight $KF | ForEach-Object { Log ("train.cmd: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed: not started"; exit 1 }
$CMD = Join-Path $HERE "train.cmd"

$ALLOW = "--run,--minutes,--max-updates,--win-scale-items,--win-scale-fight,--h2-choice-warm,--lev-from,--h2-wadd,--fgt-gate,--intent-seek,--aux-heads,--near23,--near-rows,--near-base,--near-slot-gumbel,--value-parts,--w24,--w24-in,--legs-yaw,--h2-cpay,--h2-hscale,--clean-fade,--wpn-med-w,--wpn-med-lam,--space-read,--readouts24,AUTO_HOP,KEY_RATE,WALK_NO_JUMP,RDRILL_P,NOWAY_MAX,WKEY_FREE,W24_FEAT,NEAR23,NEAR_FIX24,PICK23,WAY23,SMALL_W,EASY_LOG,STUCK_LOG,SPACE_TRUTH"
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E22 "train.cmd") "--allow=$ALLOW" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against 2.2e command): not started"; exit 1 }

& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ck $FROM "--allow=AUTO_HOP,KEY_RATE,WALK_NO_JUMP,RDRILL_P,NOWAY_MAX,WKEY_FREE,W24_FEAT,NEAR23,NEAR_FIX24,EASY_LOG,STUCK_LOG" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against policy_end_22e.pt): not started"; exit 1 }

if (-not $DryRun) { & $PY (Join-Path $ROOT "tools\run\backup.py") | ForEach-Object { Log $_ } }
New-Item -ItemType Directory -Force (Join-Path $R1 "snapshots"), (Join-Path $R1 "keep"), (Join-Path $R1 "watch") | Out-Null
& $PY (Join-Path $HERE "start_live.py") $LIVE0 (Join-Path $R1 "live.json") | ForEach-Object { Log ("live.json: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "start_live.py failed: not started"; exit 1 }
& $PY (Join-Path $HERE "start_values.py") $CMD (Join-Path $R1 "live.json") | Where-Object { $_ -notmatch "^ok" } | ForEach-Object { Log ("start values: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "start_values.py failed: not started"; exit 1 }
$env:QLBOT_ROOT = $ROOT
& $PY (Join-Path $HERE "accept_24a.py") (Join-Path $R1 "live.json") $CMD | ForEach-Object { Log ("live accept: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "accept_24a.py failed: not started"; exit 1 }

$K = Join-Path $R1 "keep"
Copy-Item $FROM (Join-Path $R1 "policy.pt"); Copy-Item $FROM (Join-Path $K "policy_start_24a.pt")
Copy-Item $OPT (Join-Path $R1 "opt.pt"); Copy-Item $OPT (Join-Path $K "opt_start_24a.pt")
$eqTmp = Join-Path $env:TEMP ("eq_chk_24a_" + $PID + ".py")
@'
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["model"]
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["model"]
d = [k for k in a if k not in b or not torch.equal(a[k], b[k])] + [k for k in b if k not in a]
print("143/143 tensors equal" if not d else "DIFF: " + str(d[:5]))
sys.exit(1 if d else 0)
'@ | Set-Content -Path $eqTmp -Encoding Ascii
$same = @(& $PY $eqTmp $FROM (Join-Path $R1 "policy.pt"))
Remove-Item $eqTmp -ErrorAction SilentlyContinue
$same | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "start tensor verification failed: not started"; exit 1 }

$SN = Join-Path $R1 "snapshots"
Get-ChildItem (Join-Path $R0 "snapshots") -Filter "anchor_*.pt" | ForEach-Object { Copy-Item $_.FullName (Join-Path $SN $_.Name) }
Copy-Item $FROM (Join-Path $SN "anchor_22e.pt")
$last8 = Get-ChildItem (Join-Path $R0 "snapshots") -Filter "snap_*.pt" | Sort-Object { [int]($_.BaseName -replace "snap_", "") } | Select-Object -Last 8
$last8 | ForEach-Object { Copy-Item $_.FullName (Join-Path $SN $_.Name) }
$CK = Join-Path $K "control_22e.pt"; $CR = Join-Path $K "control_21d.pt"
Copy-Item $FROM $CK; Copy-Item $C21D $CR
Copy-Item $LSE (Join-Path $R1 "live_settings.env")

$psTmp = Join-Path $env:TEMP ("panel_24a_" + $PID + ".py")
@'
import sys
sys.path.insert(0, sys.argv[1])
import aim2_levels as A
_, _, e = A.TABLE4["default"]
d = dict(A.COMMON, **e)
keep = (
    "AIM_LEVEL,PERCEPT_SPEED,AIM2,AIM2_SPLIT,AIM2_FOCUS,AIM2_FLINCH,PERCEPT_SIGMA,PERCEPT_TAU,"
    "SURPRISE_MS,MOTOR_NOISE,MOTOR_BASE,AIM2_W,AIM2_SPLIT_W,AIM2_FOCUS_GAIN,AIM2_FOCUS_SIG,"
    "AIM2_C_SLIP,AIM2_S0,AIM2_CAP_SLIP,AIM2_C_ECC,AIM2_E0,AIM2_CAP_ECC,FLINCH_PER_DMG,FLINCH_MAX,"
    "FLINCH_TAU,VEL_DELAY_MS,VEL_WEBER,RANGE_WEBER,AIM3,AIM3_W,AIM3_SIZE_A,AIM3_SIZE_B,"
    "AIM3_PURSUIT_TAU,AIM3_PURSUIT_GAIN,AIM3_FIX_TAU,AIM3_LEAD,AIM3_RELOAD"
).split(",")
extra = (
    ",KNOCK_QL=1,KNOCK_NOW=1,KEEP_ZONE=1,KEEP_SIG=1,FIGHT=1,OUT_LIVE=1.5,AHEAD_IN=1,"
    "AUTO_HOP=0,KEY_RATE=12,WALK_NO_JUMP=0,NOWAY_MAX=1,WKEY_FREE=1,W24_FEAT=1,"
    "NEAR23=1,NEAR_FIX24=1,EASY_LOG=1,STUCK_LOG=1"
)
print(",".join("{}={}".format(k, d[k]) for k in keep) + extra)
'@ | Set-Content -Path $psTmp -Encoding Ascii
$PANEL = (& $PY $psTmp (Join-Path $ROOT "tools")).Trim()
Remove-Item $psTmp -ErrorAction SilentlyContinue
Log ("PANEL_SETS: " + $PANEL)
if ($DryRun) { Log "DRY RUN COMPLETE: all checks passed and files written in $R1; nothing launched"; exit 0 }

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
Log ("TRAINER STARTED (detached WMI) at " + $T0 + ": cmd " + $tPid)
$ST = Join-Path $R1 "live_status.json"; $tStart = Get-Date
while (-not (Test-Path $ST) -and ((Get-Date) - $tStart).TotalMinutes -lt 10) {
    $alive = Get-Process -Id $tPid -ErrorAction SilentlyContinue
    if (-not $alive) { break }
    Start-Sleep 3
}
$st = if (Test-Path $ST) { Get-Content $ST -Raw | ConvertFrom-Json } else { $null }
if ($null -eq $st -or $st.status -ne "applied") {
    Log ("THE TRAINER DID NOT APPLY live.json (" + $(if ($null -eq $st) { "trainer exited or timed out; see duel_gru_2_4a.log" } else { $st.reason }) + "): helpers not started")
    exit 1
}
Log ("live.json applied by trainer before first rollout (" + $st.time + ")")

$WD = Join-Path $R1 "watch"
$CHECK_AT_STR = (1..50 | ForEach-Object { $_ * 20 }) -join ","
$CHECK_REF_STR = (1..12 | ForEach-Object { $_ * 80 }) -join ","
$commonEnv = @(
    "@echo off",
    "cd /d `"$ROOT`"",
    "set `"CTRL_PREV=$CK`"",
    "set `"CTRL_PREV_LABEL=control (2.2e end)`"",
    "set `"PANEL_SETS=$PANEL`"",
    "set `"CHECK_DELAYS=100,175`"",
    "set `"CHECK_ALARMS=1`"",
    "set `"CTRL_REF=$CR`"",
    "set `"CTRL_REF_LABEL=control (2.1d end)`"",
    "set `"CTRL_TABLE=`"",
    "set `"PANEL_RUN=$RUN`"",
    "set `"PANEL_CTRL=$CK`"",
    "set `"CHECK_RULE=0`"",
    "set `"CHECK_GAMES=20`"",
    "set `"CHECK_AT=$CHECK_AT_STR`"",
    "set `"CHECK_REF_AT=$CHECK_REF_STR`"",
    "set `"CHECK_END=1`"",
    "set `"CHECK_CYPHER=1`"",
    "set `"RACE_MEASURE=`"",
    "set `"CHECK_RACE_BASE=`"",
    "set `"CHECK_BATCH=4`"",
    "set `"PANEL_PAR=2`"",
    "set `"PANEL_PAR_BUSY=1`""
)
$wCmd = Join-Path $WD "run_watch.cmd"
($commonEnv + @("start `"`" /b /wait /affinity 3C3C `"$PY`" `"$ROOT\tools\run\watch.py`" $RUN >> `"$WD\watch_stdout.log`" 2>> `"$WD\watch_stderr.log`"")) | Set-Content -Path $wCmd -Encoding Ascii
$rCmd = Join-Path $WD "run_ramp.cmd"
($commonEnv + @("start `"`" /b /wait /affinity 3C3C `"$PY`" `"$HERE\ramp_24a.py`" $RUN >> `"$WD\ramp_stdout.log`" 2>> `"$WD\ramp_stderr.log`"")) | Set-Content -Path $rCmd -Encoding Ascii
$sCmd = Join-Path $WD "run_selfplay.cmd"
($commonEnv + @("start `"`" /b /wait /affinity 3C3C `"$PY`" `"$ROOT\tools\run\selfplay_loop.py`" $RUN --every 40 --games 5 --par 1 >> `"$WD\selfplay_stdout.log`" 2>> `"$WD\selfplay_stderr.log`"")) | Set-Content -Path $sCmd -Encoding Ascii

$wPid = SpawnDetached ("cmd.exe /c `"" + $wCmd + "`"") $ROOT
$rPid = SpawnDetached ("cmd.exe /c `"" + $rCmd + "`"") $ROOT
$sPid = SpawnDetached ("cmd.exe /c `"" + $sCmd + "`"") $ROOT
Log ("STARTED " + $T0 + " | trainer=" + $tPid + " | watcher=" + $wPid + " | ramp=" + $rPid + " | selfplay=" + $sPid)
exit 0

# 2.3c (docs/runs/2.3/2.3c/CARD.md; the build: BUILD.md). RUNS ONLY ON THE OWNER'S COMMAND (CLAUDE.md hard rule 2). Run it from the checkout that holds data\.
# From 2.2e's end (keep\policy_end_22e.pt with keep\opt_end_22e.pt, copied as they are: the start IS 2.2e's end, every tensor equal, checked; the new parts
# (the nearby rows' scorer "near", the value parts vpi, vpw, h2vw) are made by the trainer at their start: the scorer's last layer and the parts at zero).
# The league: 2.2e's anchors, 2.2e's end as an anchor (the control in the league), 2.2e's last 8 snapshots. The control: 2.2e's end; the long-term control
# 2.1d's end. The command (make_files.py): 2.2e's with 2.3c's changes (NEAR23, PICK23, WAY23, SMALL_W, EASY_LOG, STUCK_LOG; --near23 1 --near-rows 0
# --value-parts 1 --intent-seek 0.5 --aux-heads place,near,fight; AUTO_HOP=0; RDRILL_P 0; 2.2e's start windows over), the win scales of win_scale_23c.json.
# The live file (start_live.py): 2.2e's last one with NEAR_ROWS 0 and SMALL_W 1; ramp_23c.py opens NEAR_ROWS over updates 0 to 10.
# THE LENGTH: -Minutes (720: the owner's 12 hours); the trainer stops at the first update's end after them, after its save.
# Refuses: no data\ here; a trainer running; a missing file; the items' fit not accepted; a firing cost above zero; the command not 2.3c's; a test switch
# in it (NR_PROBE, RDR_PROBE, RDRILL_ALL, RACE); a difference from 2.2e's command or from the start file's settings beyond BUILD.md's names; the command's
# start values not the live file's; a live.json the trainer would refuse; the start not 2.2e's end to the tensor; a run folder that already has a policy.pt.
# Then: the backup; the trainer (0xC03C3), the watcher (checks: 200 games every 20 updates and the end, every fourth also against 2.1d's end), the ramp
# and the self-play logger (0x3C3C), every window hidden, DETACHED: the script RETURNS as soon as they are launched and prints the start time and the PIDs.
# The monitoring session (MONITOR.md) checks from there that live.json was applied (live_status.json "applied") and the first update.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File docs\runs\2.3\2.3c\start.ps1 [-Minutes 720] [-Updates 1000]
# -DryRun: every check and every file made, into data\sim_runs\scratch_23c_dryrun<-DryRunTag> (log: start_dryrun.log); nothing started, no backup.
param([int]$Minutes = 720, [int]$Updates = 1000, [switch]$DryRun, [string]$DryRunTag = "")
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$C22 = Join-Path $ROOT "docs\runs\2.2\2.2c"
$E22 = Join-Path $ROOT "docs\runs\2.2\2.2e"
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$SR = Join-Path $ROOT "data\sim_runs"
$R0 = Join-Path $SR "duel_gru_2_2e"
$RUN = if ($DryRun) { "scratch_23c_dryrun" + $DryRunTag } else { "duel_gru_2_3c" }
$R1 = Join-Path $SR $RUN
$LOG = Join-Path $HERE $(if ($DryRun) { "start_dryrun.log" } else { "start.log" })
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }

if ($Minutes -le 60) { Log "-Minutes $Minutes (over 60 needed): not started"; exit 1 }
if (-not (Test-Path (Join-Path $ROOT "data"))) { Log "NO data FOLDER IN $ROOT (a worktree?): run it from the main checkout: not started"; exit 1 }
if ((Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*train_duel_rnn*" } | Measure-Object).Count -gt 0) { Log "A TRAINER IS RUNNING: not started"; exit 1 }
$FROM = Join-Path $R0 "keep\policy_end_22e.pt"; $OPT = Join-Path $R0 "keep\opt_end_22e.pt"
$C21D = Join-Path $SR "duel_gru_2_1d\keep\policy_end_21d.pt"
$JUDGE = Join-Path $SR "judge\judge_v060_wpn.npz"
$ITEMS = Join-Path $ROOT "docs\runs\2.2\2.2b\items_22b.json"
$WS = Join-Path $HERE "win_scale_23c.json"
$LIVE0 = Join-Path $R0 "live.json"; $LSE = Join-Path $R0 "live_settings.env"
foreach ($p in @($FROM, $OPT, $C21D, $JUDGE, $ITEMS, $WS, $LIVE0, $LSE, (Join-Path $HERE "start_values.py"), (Join-Path $E22 "train.cmd"))) { if (-not (Test-Path $p)) { Log "MISSING ${p}: not started"; exit 1 } }
if (Test-Path (Join-Path $R1 "policy.pt")) { Log "$R1 already has a policy.pt: not started (nothing overwritten)"; exit 1 }

# the command: 2.2e's with 2.3c's changes and the measured win scales; the judge's guard inside make_files.py
$ki = & $PY -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['k_items'] >= 1 and d['k_fight'] >= 1; print('{:.4g} {:.4g}'.format(d['k_items'], d['k_fight']))" $WS
if ($LASTEXITCODE -ne 0) { Log "win_scale_23c.json unreadable or a scale under 1: not started"; exit 1 }
$KI, $KF = $ki.Trim().Split(" ")
& $PY (Join-Path $HERE "make_files.py") $Minutes $Updates --win-scale-items $KI --win-scale-fight $KF | ForEach-Object { Log ("train.cmd, $Minutes minutes, $Updates updates: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed: not started"; exit 1 }
$CMD = Join-Path $HERE "train.cmd"
& $PY -c "import re, sys; t = open(sys.argv[1]).read(); s = lambda n: float((re.findall(r'^set ' + n + r'=(\S*)\s*$', t, re.M) or ['0'])[-1] or 0); bad = {n: s(n) for n in ('SHOT_COST', 'RG_FAR_PRICE', 'BLIND_FIRE_W', 'BLIND_RL_DMG', 'COST_FIRE_W') if s(n) != 0}; print('no firing cost in the command: every one at zero' if not bad else 'A FIRING COST ABOVE ZERO: ' + str(bad)); sys.exit(1 if bad else 0)" $CMD | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "a firing cost above zero: not started"; exit 1 }
& $PY -c "import re, sys; t = open(sys.argv[1]).read(); g = lambda n: (re.findall(r'^set ' + n + r'=(\S*)\s*$', t, re.M) or [None])[-1]; want = dict(NEAR23='1', PICK23='1', WAY23='1', SMALL_W='1', EASY_LOG='1', STUCK_LOG='1', AUTO_HOP='0', RDRILL='1', RDRILL_P='0', RAIL_PICK_PAY='0', RAIL_FAR_PAY='0.2', PAY_SPLIT='1', JUMP_EVERY='1'); bad = {n: g(n) for n, v in want.items() if g(n) != v}; bad.update({n: g(n) for n in ('NR_PROBE', 'RDR_PROBE', 'RDRILL_ALL', 'RACE', 'RACE_P', 'RACE_B') if g(n) is not None}); bad.update({} if all(x in t for x in (' --gamma 0.999 ', ' --react-ms 100 --acquire-ms 175 ', ' --lev-from 0 ', ' --h2-choice-warm 0 ', ' --near23 1 --near-rows 0 --value-parts 1 ', ' --intent-seek 0.5 ', ' --item-reward 0 ', ' --aux-heads place,near,fight ')) else {'trainer arguments': 'not as the card'}); print('2.3c s switches, AUTO_HOP 0, the drill off, the pays as the card: ' + str(want) if not bad else 'THE COMMAND IS NOT 2.3c s: ' + str(bad)); sys.exit(1 if bad else 0)" $CMD | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "the command is not as the card (or a test switch is in it): not started"; exit 1 }
$ALLOW = "--run,--minutes,--max-updates,--win-scale-items,--win-scale-fight,--h2-choice-warm,--lev-from,--h2-wadd,--fgt-gate,--intent-seek,--aux-heads,--near23,--near-rows,--value-parts,AUTO_HOP,RDRILL_P,NEAR23,PICK23,WAY23,SMALL_W,EASY_LOG,STUCK_LOG"
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E22 "train.cmd") "--allow=$ALLOW" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against 2.2e's command): not started"; exit 1 }
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ck $FROM "--allow=AUTO_HOP,RDRILL_P,NEAR23,EASY_LOG,STUCK_LOG" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against the start file, 2.2e's end): not started"; exit 1 }

if (-not $DryRun) { & $PY (Join-Path $ROOT "tools\run\backup.py") | ForEach-Object { Log $_ } }
New-Item -ItemType Directory -Force (Join-Path $R1 "snapshots"), (Join-Path $R1 "keep"), (Join-Path $R1 "watch") | Out-Null
& $PY (Join-Path $HERE "start_live.py") $LIVE0 (Join-Path $R1 "live.json") | ForEach-Object { Log ("live.json: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "live.json not made from 2.2e's last live.json: not started"; exit 1 }
& $PY (Join-Path $HERE "start_values.py") $CMD (Join-Path $R1 "live.json") | Where-Object { $_ -notmatch "^ok" } | ForEach-Object { Log ("start values: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE COMMAND'S START VALUES ARE NOT THE LIVE FILE'S (start_values.py): not started"; exit 1 }
$env:QLBOT_ROOT = $ROOT
& $PY (Join-Path $HERE "accept_23c.py") (Join-Path $R1 "live.json") $CMD | ForEach-Object { Log ("live accept: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE TRAINER WOULD REFUSE live.json (or a live name at an end of its range): not started"; exit 1 }

# the start: 2.2e's end as it is, with its optimizer; the league; the controls
$K = Join-Path $R1 "keep"
Copy-Item $FROM (Join-Path $R1 "policy.pt"); Copy-Item $FROM (Join-Path $K "policy_start_23c.pt")
Copy-Item $OPT (Join-Path $R1 "opt.pt"); Copy-Item $OPT (Join-Path $K "opt_start_23c.pt")
$same = @(& $PY -c "import sys, torch; a = torch.load(sys.argv[1], map_location='cpu', weights_only=False)['model']; b = torch.load(sys.argv[2], map_location='cpu', weights_only=False)['model']; d = [k for k in a if k not in b or not torch.equal(a[k], b[k])] + [k for k in b if k not in a]; print('the start is 2.2e s end: {} of {} tensors equal'.format(len(a) - len(d), len(a)) if not d else 'THE START DIFFERS FROM 2.2e S END: ' + str(d[:5])); sys.exit(1 if d else 0)" $FROM (Join-Path $R1 "policy.pt"))
$same | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "the start file is not 2.2e's end: not started"; exit 1 }
$SN = Join-Path $R1 "snapshots"
Get-ChildItem (Join-Path $R0 "snapshots") -Filter "anchor_*.pt" | ForEach-Object { Copy-Item $_.FullName (Join-Path $SN $_.Name) }
Copy-Item $FROM (Join-Path $SN "anchor_22e.pt")
$last8 = Get-ChildItem (Join-Path $R0 "snapshots") -Filter "snap_*.pt" | Sort-Object { [int]($_.BaseName -replace "snap_", "") } | Select-Object -Last 8
$last8 | ForEach-Object { Copy-Item $_.FullName (Join-Path $SN $_.Name) }
$CK = Join-Path $K "control_22e.pt"; $CR = Join-Path $K "control_21d.pt"
Copy-Item $FROM $CK; Copy-Item $C21D $CR
Copy-Item $LSE (Join-Path $R1 "live_settings.env")
Log ("from " + $FROM + " with " + $OPT + "; the league: " + (Get-ChildItem $SN -Filter "anchor_*.pt").Count + " anchors (2.2e's and its end) and 2.2e's last 8 snapshots (" + (($last8 | ForEach-Object { $_.Name }) -join ", ") + "); the controls " + $CK + " and " + $CR + "; the win scales " + $KI + " (items) and " + $KF + " (fight)")
$PANEL = (& $PY -c "import sys; sys.path.insert(0, r'$ROOT\tools'); import aim2_levels as A; r, q, e = A.TABLE4['default']; d = dict(A.COMMON, **e); keep = 'AIM_LEVEL,PERCEPT_SPEED,AIM2,AIM2_SPLIT,AIM2_FOCUS,AIM2_FLINCH,PERCEPT_SIGMA,PERCEPT_TAU,SURPRISE_MS,MOTOR_NOISE,MOTOR_BASE,AIM2_W,AIM2_SPLIT_W,AIM2_FOCUS_GAIN,AIM2_FOCUS_SIG,AIM2_C_SLIP,AIM2_S0,AIM2_CAP_SLIP,AIM2_C_ECC,AIM2_E0,AIM2_CAP_ECC,FLINCH_PER_DMG,FLINCH_MAX,FLINCH_TAU,VEL_DELAY_MS,VEL_WEBER,RANGE_WEBER,AIM3,AIM3_W,AIM3_SIZE_A,AIM3_SIZE_B,AIM3_PURSUIT_TAU,AIM3_PURSUIT_GAIN,AIM3_FIX_TAU,AIM3_LEAD,AIM3_RELOAD'.split(','); print(','.join('{}={}'.format(k, d[k]) for k in keep) + ',KNOCK_QL=1,KNOCK_NOW=1,KEEP_ZONE=1,KEEP_SIG=1,FIGHT=1,OUT_LIVE=1.5,AHEAD_IN=1,AUTO_HOP=0,NEAR23=1,EASY_LOG=1,STUCK_LOG=1')").Trim()
Log ("the checks' play (both seats, aim4, AUTO_HOP=0, his nearby rows at the save's share, the easy items' and stuck counters on his seats): PANEL_SETS " + $PANEL + "; CHECK_DELAYS 100,175")
if ($DryRun) { Log "DRY RUN: every check passed and every file is made in $R1; the backup, the trainer, the watcher, the ramp and the logger NOT started"; exit 0 }

$t = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $CMD -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru
$T0 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Log ("TRAINER STARTED at " + $T0 + ": cmd " + $t.Id + ", from 2.2e's end, " + $Minutes + " minutes (it stops at the first update's end after them, after its save), at most " + $Updates + " updates")
$WD = Join-Path $R1 "watch"
$env:CTRL_PREV = $CK; $env:CTRL_PREV_LABEL = "the control (2.2e's end)"
$env:PANEL_SETS = $PANEL
$env:CHECK_DELAYS = "100,175"; $env:CHECK_ALARMS = "1"
$env:CTRL_REF = $CR; $env:CTRL_REF_LABEL = "2.1d's end (the long-term control)"
Remove-Item Env:\CTRL_TABLE -ErrorAction SilentlyContinue
$env:PANEL_RUN = $RUN; $env:PANEL_CTRL = $CK; $env:CHECK_RULE = "0"
$env:CHECK_GAMES = "20"                                               # 200 games a check (20 a map)
$env:CHECK_AT = (1..50 | ForEach-Object { $_ * 20 }) -join ","        # (every 20 updates: the owner's standing rule; a bound never reached in 12 hours)
$env:CHECK_REF_AT = (1..12 | ForEach-Object { $_ * 80 }) -join ","     # (every fourth check also against 2.1d's end)
$env:CHECK_END = "1"
$env:CHECK_CYPHER = "1"
Remove-Item Env:\RACE_MEASURE -ErrorAction SilentlyContinue
Remove-Item Env:\CHECK_RACE_BASE -ErrorAction SilentlyContinue
$CHK = [IntPtr]0x3C3C
$env:CHECK_BATCH = "4"; $env:PANEL_PAR = "2"; $env:PANEL_PAR_BUSY = "1"
$w = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\watch.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "watch_stdout.log") -RedirectStandardError (Join-Path $WD "watch_stderr.log")
$w.ProcessorAffinity = $CHK
$r = Start-Process -FilePath $PY -ArgumentList (Join-Path $HERE "ramp_23c.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "ramp_stdout.log") -RedirectStandardError (Join-Path $WD "ramp_stderr.log")
$r.ProcessorAffinity = $CHK
$s = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\selfplay_loop.py"), $RUN, "--every", "40", "--games", "5", "--par", "1" -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "selfplay_stdout.log") -RedirectStandardError (Join-Path $WD "selfplay_stderr.log")
$s.ProcessorAffinity = $CHK
Log ("STARTED " + $T0 + " | trainer cmd " + $t.Id + " | watcher " + $w.Id + " (checks every 20 updates and the end, 200 games, every fourth also against 2.1d's end) | ramp " + $r.Id + " (ramp_23c.py: NEAR_ROWS 0 -> 1 over updates 0 to 10; the card's lines) | self-play logger " + $s.Id + " | helpers on 0x3C3C. The script returns now: the monitoring session checks live_status.json and the first update (MONITOR.md)")
exit 0

# 2.3b (docs/runs/2.3/2.3b/CARD.md; the build: BUILD.md). RUNS ONLY ON THE OWNER'S COMMAND (CLAUDE.md hard rule 2). Run it from the checkout that holds data\.
# From 2.2e's end (keep\policy_end_22e.pt with keep\opt_end_22e.pt, copied as they are: the start IS 2.2e's end, every tensor equal, checked; the race's
# own value output is not in the file and starts at zero). The league: 2.2e's anchors, 2.2e's end as an anchor (the control in the league), 2.2e's last
# 8 snapshots. The control: 2.2e's end; the long-term control 2.1d's end. Nothing from 2.3a.
# The command (make_files.py): 2.2e's with the races of 2.3b (RACE=1 RACE_B=1 RACE_P RACE_A RACE_REF RACE_OWN=0 RACE_LOG), KEY_RATE (key_rate_23b.json),
# AUTO_HOP=0, RDRILL_P 0, 2.2e's start windows over (--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0). A from race_scale_23b.json. The live
# file (start_live.py): 2.2e's last one with RACE_P and RACE_OWN 0.
# THE STOP: -StopAt is REQUIRED (no default: the owner gives the stop time); the trainer's --minutes are the minutes from its launch to it; it stops at the
# first update's end after them, after its save.
# Refuses: no data\ here; a trainer running; a missing file; the items' fit not accepted; a firing cost above zero; the command not 2.3b's; a test switch
# in it (RACE_ALL, RACE_FIX, RDR_PROBE, RDRILL_ALL, RACE_LEGS, RACE_GAMMA, RACE_GHOSTS); a difference from 2.2e's command or from the start file's settings
# beyond BUILD.md's names; the command's start values not the live file's; a live.json the trainer would refuse; the start not 2.2e's end to the tensor;
# a run folder that already has a policy.pt; -StopAt less than 90 minutes away. Then: the backup; the trainer (0xC03C3), the watcher (checks every 20
# updates and the end, 200 games, every fourth also against 2.1d's end; no races' measurement), the ramp and the self-play logger (0x3C3C), every window
# hidden, DETACHED: the script RETURNS as soon as they are launched and prints the start time and the PIDs.
# The monitoring session (MONITOR.md) checks from there that live.json was applied (live_status.json "applied") and the first update.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File docs\runs\2.3\2.3b\start.ps1 -StopAt "<yyyy-MM-dd HH:mm>" [-Updates 1000] [-RaceP 0.20]
# -DryRun: every check and every file made, into data\sim_runs\scratch_23b_dryrun<-DryRunTag> (log: start_dryrun.log); nothing started, no backup.
param([string]$StopAt = "", [int]$Updates = 1000, [string]$RaceP = "", [switch]$DryRun, [string]$DryRunTag = "")
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$C22 = Join-Path $ROOT "docs\runs\2.2\2.2c"
$E22 = Join-Path $ROOT "docs\runs\2.2\2.2e"
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$SR = Join-Path $ROOT "data\sim_runs"
$R0 = Join-Path $SR "duel_gru_2_2e"
$RUN = if ($DryRun) { "scratch_23b_dryrun" + $DryRunTag } else { "duel_gru_2_3b" }
$R1 = Join-Path $SR $RUN
$LOG = Join-Path $HERE $(if ($DryRun) { "start_dryrun.log" } else { "start.log" })
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }
function MinutesLeft() { [int][Math]::Floor(([datetime]::Parse($StopAt) - (Get-Date)).TotalMinutes) }
if (-not $StopAt) { Log "-StopAt is required (the owner's stop time, e.g. -StopAt `"2026-11-26 08:00`"; no default): not started"; exit 1 }
if (-not $RaceP) { $RaceP = (Get-Content (Join-Path $HERE "race_p.txt") -Raw).Trim() }

$Minutes = MinutesLeft
if ($Minutes -le 90) { Log "-StopAt $StopAt is $Minutes minutes away (over 90 needed): not started"; exit 1 }
if (-not (Test-Path (Join-Path $ROOT "data"))) { Log "NO data FOLDER IN $ROOT (a worktree?): run it from the main checkout: not started"; exit 1 }
if ((Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*train_duel_rnn*" } | Measure-Object).Count -gt 0) { Log "A TRAINER IS RUNNING: not started"; exit 1 }
$FROM = Join-Path $R0 "keep\policy_end_22e.pt"; $OPT = Join-Path $R0 "keep\opt_end_22e.pt"
$C21D = Join-Path $SR "duel_gru_2_1d\keep\policy_end_21d.pt"
$JUDGE = Join-Path $SR "judge\judge_v060_wpn.npz"
$ITEMS = Join-Path $ROOT "docs\runs\2.2\2.2b\items_22b.json"
$LEGS = Join-Path $ROOT "sim\race_legs.json"
$SCALE = Join-Path $HERE "race_scale_23b.json"
$KR = Join-Path $HERE "key_rate_23b.json"
$BASE = Join-Path $HERE "race_base.json"
$LIVE0 = Join-Path $R0 "live.json"; $LSE = Join-Path $R0 "live_settings.env"
foreach ($p in @($FROM, $OPT, $C21D, $JUDGE, $ITEMS, $LEGS, $SCALE, $KR, $BASE, $LIVE0, $LSE, (Join-Path $C22 "start_values.py"), (Join-Path $E22 "train.cmd"))) { if (-not (Test-Path $p)) { Log "MISSING ${p}: not started"; exit 1 } }
if (Test-Path (Join-Path $R1 "policy.pt")) { Log "$R1 already has a policy.pt: not started (nothing overwritten)"; exit 1 }

# A (change 4) and KEY_RATE (change 11): from their measurements
$ak = & $PY -c "import json, sys; a = json.load(open(sys.argv[1]))['A']; k = json.load(open(sys.argv[2]))['KEY_RATE']; assert a > 0 and k >= 8; print('{:.6g} {:g}'.format(a, k))" $SCALE $KR
if ($LASTEXITCODE -ne 0) { Log "race_scale_23b.json or key_rate_23b.json unreadable (A above 0, KEY_RATE at least 8): not started"; exit 1 }
$RA, $KEYR = $ak.Trim().Split(" ")
& $PY (Join-Path $HERE "make_files.py") $Minutes $Updates --race-p $RaceP --race-a $RA --key-rate $KEYR | ForEach-Object { Log ("train.cmd, $Minutes minutes, $Updates updates: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed: not started"; exit 1 }
$CMD = Join-Path $HERE "train.cmd"
& $PY -c "import re, sys; t = open(sys.argv[1]).read(); s = lambda n: float((re.findall(r'^set ' + n + r'=(\S*)\s*$', t, re.M) or ['0'])[-1] or 0); bad = {n: s(n) for n in ('SHOT_COST', 'RG_FAR_PRICE', 'BLIND_FIRE_W', 'BLIND_RL_DMG', 'COST_FIRE_W') if s(n) != 0}; print('no firing cost in the command: every one at zero' if not bad else 'A FIRING COST ABOVE ZERO: ' + str(bad)); sys.exit(1 if bad else 0)" $CMD | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "a firing cost above zero: not started"; exit 1 }
& $PY -c "import re, sys; t = open(sys.argv[1]).read(); g = lambda n: (re.findall(r'^set ' + n + r'=(\S*)\s*$', t, re.M) or [None])[-1]; want = dict(RACE='1', RACE_B='1', RACE_P=sys.argv[2], RACE_A=sys.argv[3], RACE_OWN='0', RACE_LOG='1', AUTO_HOP='0', KEY_RATE=sys.argv[4], RDRILL='1', RDRILL_P='0', RAIL_PICK_PAY='0', RAIL_FAR_PAY='0.2', PAY_SPLIT='1', JUMP_EVERY='1'); bad = {n: g(n) for n, v in want.items() if g(n) != v}; bad.update({n: g(n) for n in ('RACE_ALL', 'RACE_FIX', 'RDR_PROBE', 'RDRILL_ALL', 'RACE_LEGS', 'RACE_GAMMA', 'RACE_GHOSTS') if g(n) is not None}); bad.update({} if ' --gamma 0.999 ' in t and ' --react-ms 100 --acquire-ms 175 ' in t and ' --lev-from 0 ' in t and ' --h2-choice-warm 0 ' in t and ' --h2-wadd 0 ' in t and ' --fgt-gate 0 ' in t and ' --win-scale-items 1 --win-scale-fight 1 ' in t else {'--gamma / delays / windows / win scales': 'not 0.999 / 100 175 / 0 0 0 0 / 1 1'}); bad.update({} if 'duel_gru_2_3b\\race_ref.json' in t and 'duel_gru_2_3b\\races' in t else {'RACE_REF / RACE_LOG_DIR': 'not the run folder s'}); print('the races of 2.3b, KEY_RATE, AUTO_HOP 0, the drill off, the pays as the card: ' + str(want) if not bad else 'THE COMMAND IS NOT 2.3b s: ' + str(bad)); sys.exit(1 if bad else 0)" $CMD $RaceP $RA $KEYR | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "the command is not as the card (or a test switch is in it): not started"; exit 1 }
$ALLOW = "--run,--minutes,--max-updates,--h2-choice-warm,--lev-from,--h2-wadd,--fgt-gate,AUTO_HOP,KEY_RATE,RACE,RACE_B,RACE_P,RACE_A,RACE_OWN,RACE_REF,RACE_LOG,RACE_LOG_DIR,RDRILL_P"
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E22 "train.cmd") "--allow=$ALLOW" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against 2.2e's command): not started"; exit 1 }
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ck $FROM "--allow=AUTO_HOP,RDRILL_P,KEY_RATE" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (against the start file, 2.2e's end): not started"; exit 1 }

if (-not $DryRun) { & $PY (Join-Path $ROOT "tools\run\backup.py") | ForEach-Object { Log $_ } }
New-Item -ItemType Directory -Force (Join-Path $R1 "snapshots"), (Join-Path $R1 "keep"), (Join-Path $R1 "watch"), (Join-Path $R1 "races") | Out-Null
& $PY (Join-Path $HERE "start_live.py") $LIVE0 (Join-Path $R1 "live.json") --race-p $RaceP | ForEach-Object { Log ("live.json: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "live.json not made from 2.2e's last live.json: not started"; exit 1 }
& $PY (Join-Path $C22 "start_values.py") $CMD (Join-Path $R1 "live.json") | Where-Object { $_ -notmatch "^ok" } | ForEach-Object { Log ("start values: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE COMMAND'S START VALUES ARE NOT THE LIVE FILE'S (start_values.py): not started"; exit 1 }
$env:QLBOT_ROOT = $ROOT
& $PY (Join-Path $HERE "accept_23b.py") (Join-Path $R1 "live.json") $CMD | ForEach-Object { Log ("live accept: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE TRAINER WOULD REFUSE live.json (or a live name at an end of its range): not started"; exit 1 }

# the start: 2.2e's end as it is, with its optimizer; the league; the controls
$K = Join-Path $R1 "keep"
Copy-Item $FROM (Join-Path $R1 "policy.pt"); Copy-Item $FROM (Join-Path $K "policy_start_23b.pt")
Copy-Item $OPT (Join-Path $R1 "opt.pt"); Copy-Item $OPT (Join-Path $K "opt_start_23b.pt")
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
Log ("from " + $FROM + " with " + $OPT + "; the league: " + (Get-ChildItem $SN -Filter "anchor_*.pt").Count + " anchors (2.2e's and its end) and 2.2e's last 8 snapshots (" + (($last8 | ForEach-Object { $_.Name }) -join ", ") + "); the controls " + $CK + " and " + $CR + "; RACE_P " + $RaceP + "; A " + $RA + "; KEY_RATE " + $KEYR + "; the reference times from the races' log (race_ref.json, every update)")
$PANEL = (& $PY (Join-Path $HERE "panel_sets.py") $KEYR).Trim()                # (panel_sets.py: aim4, AUTO_HOP=0, KEY_RATE; KEEP_ZONE and KEEP_SIG out, as training)
Log ("the checks' play (both seats, aim4, AUTO_HOP=0, KEY_RATE=" + $KEYR + "): PANEL_SETS " + $PANEL + "; CHECK_DELAYS 100,175")
if ($DryRun) { Log "DRY RUN: every check passed and every file is made in $R1; the backup, the trainer, the watcher, the ramp and the logger NOT started"; exit 0 }

# the minutes to the stop, now: the command written again with them and checked again (only --minutes may differ)
$Minutes2 = MinutesLeft
if ($Minutes2 -le 60) { Log "-StopAt $StopAt is $Minutes2 minutes away now: not started"; exit 1 }
& $PY (Join-Path $HERE "make_files.py") $Minutes2 $Updates --race-p $RaceP --race-a $RA --key-rate $KEYR | ForEach-Object { Log ("train.cmd again, $Minutes2 minutes to $StopAt, $Updates updates: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed the second time: not started"; exit 1 }
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E22 "train.cmd") "--allow=$ALLOW" | Select-Object -Last 1 | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED the second time: not started"; exit 1 }
$t = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $CMD -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru
$T0 = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Log ("TRAINER STARTED at " + $T0 + ": cmd " + $t.Id + ", from 2.2e's end, " + $Minutes2 + " minutes (to " + $StopAt + "; it stops at the first update's end after them, after its save), at most " + $Updates + " updates")
$WD = Join-Path $R1 "watch"
$env:CTRL_PREV = $CK; $env:CTRL_PREV_LABEL = "the control (2.2e's end)"
$env:PANEL_SETS = $PANEL
$env:CHECK_DELAYS = "100,175"; $env:CHECK_ALARMS = "1"
$env:CTRL_REF = $CR; $env:CTRL_REF_LABEL = "2.1d's end (the long-term control)"
Remove-Item Env:\CTRL_TABLE -ErrorAction SilentlyContinue
$env:PANEL_RUN = $RUN; $env:PANEL_CTRL = $CK; $env:CHECK_RULE = "0"
$env:CHECK_GAMES = "20"                                               # 200 games a check
$env:CHECK_AT = (1..15 | ForEach-Object { $_ * 20 }) -join ","        # (every 20 updates: a bound never reached by 08:00)
$env:CHECK_REF_AT = (1..4 | ForEach-Object { $_ * 80 }) -join ","     # (every fourth check also against 2.1d's end)
$env:CHECK_END = "1"
$env:CHECK_CYPHER = "1"
Remove-Item Env:\RACE_MEASURE -ErrorAction SilentlyContinue            # (no races' measurement: the reference times come from the training races' log)
$env:CHECK_RACE_BASE = $BASE                                          # (the hit-rate alarm on every check: the start's, AUTO_HOP=0 and KEY_RATE)
$CHK = [IntPtr]0x3C3C
$env:CHECK_BATCH = "4"; $env:PANEL_PAR = "2"; $env:PANEL_PAR_BUSY = "1"
$w = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\watch.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "watch_stdout.log") -RedirectStandardError (Join-Path $WD "watch_stderr.log")
$w.ProcessorAffinity = $CHK
$r = Start-Process -FilePath $PY -ArgumentList (Join-Path $HERE "ramp_23b.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "ramp_stdout.log") -RedirectStandardError (Join-Path $WD "ramp_stderr.log")
$r.ProcessorAffinity = $CHK
$s = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\selfplay_loop.py"), $RUN, "--every", "40", "--games", "5", "--par", "1" -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "selfplay_stdout.log") -RedirectStandardError (Join-Path $WD "selfplay_stderr.log")
$s.ProcessorAffinity = $CHK
Log ("STARTED " + $T0 + " | trainer cmd " + $t.Id + " | watcher " + $w.Id + " (checks every 20 updates and the end, 200 games, every fourth also against 2.1d's end; no races' measurement) | ramp " + $r.Id + " (ramp_23b.py: no dial written; the races', the log's and the games' lines; the card's alarms) | self-play logger " + $s.Id + " | helpers on 0x3C3C. The script returns now: the monitoring session checks live_status.json and the first update (MONITOR.md)")
exit 0

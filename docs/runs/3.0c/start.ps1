# 3.0c (qlbot2 docs/runs/3.0c/CARD.md, the owner's decisions 1-9; the build: BUILD.md). RUNS ONLY ON THE OWNER'S COMMAND (CLAUDE.md hard rule 2). Run it from the checkout that holds data\.
# From 2.2e's end (keep\policy_end_22e.pt + opt_end_22e.pt), converted by tools/init_30a.py exactly as 3.0a's and 3.0b's starts were (list 30a, the 61/35 steps
# with the new ones closed, the dead 13th head out), then widened by tools/init_30c.py to list 30c (the 9 finger inputs at zero weight, their mean and spread
# measured on the start's own play: finger_stats_30c.json), and checked to answer as 2.2e's end (3.0a's conv_test_30a.py / conv_table_30a.py) and as the
# 30a-converted start (widen_test_30c.py: no action difference). The league (2.2e's 10 anchors and its end) converted and widened the same way (fixed: their
# steps never open); the controls (2.2e's end, 2.1d's end) as 3.0b's (the checks give each network its own columns by name).
# The command (make_files.py): 3.0b's as it ran with aim_1.0, FIRE_HOLD 4, the finger inputs, KEY_SETS / --key-sets, OWN_PROJ_VIEW, DODGE_SEEN, the round
# mix 75 / 25 by time (GAME_P, PRO_START_P, MIX_FIRST), PRO_WAYS out, no width bonus on turn and pitch, no people's lesson for the brain.
# THE STOP: --minutes is the minutes from the trainer's launch to -Until (default 06:00 on 2026-12-07), worked out just before the launch; the trainer counts
# them from its own clock's start (after its loading) and stops after the first save at or past them (it saves when it stops); --max-updates 1000 does not
# stop it first. Then the ramp keeps keep\policy_end_30c.pt + opt_end_30c.pt and writes PLAYED.md, the watcher plays the end check.
# The ramp (ramp_30c.py): every dial from its start to its end over updates 0 -> 25 on the clock, then held; never held or stepped back.
# The checks (tools/run/watch.py, queued, none skipped): 200 games every 20 updates against the control (2.2e's end converted), every fourth also against
# 2.1d's end, and the end; their settings are training's: PANEL_SETS from tools/run/checks_arena.py build (the command and the ramp's held live values,
# clock 25), verified here.
# Refuses: no data\ here; a trainer running; a missing file; the conversion not answering as 2.2e's end; the widening changing an action; the command not
# 3.0c's; a difference from 3.0b's command beyond the names listed (each justified below); the round mix not 75 / 25 with MIX_FIRST; the checks' settings
# not training's; the command's start values not the live file's; a live.json the trainer would refuse; a run folder that already has a policy.pt; under
# 60 minutes to -Until. Then: the backup; the trainer (0xC03C3), the watcher, the ramp and the self-play logger (0x3C3C). Every window hidden.
# Usage (PowerShell):  powershell -ExecutionPolicy Bypass -File docs\runs\3.0\3.0c\start.ps1 [-Until "2026-12-07 06:00"]
# -DryRun: every check and every file made, into data\sim_runs\scratch_30c_dryrun<-DryRunTag> (log: start_dryrun.log); nothing started, no backup.
param([string]$Until = "2026-12-07 06:00", [switch]$DryRun, [string]$DryRunTag = "")
$ErrorActionPreference = "Stop"
$HERE = Split-Path -Parent $MyInvocation.MyCommand.Path
$ROOT = (Resolve-Path (Join-Path $HERE "..\..\..\..")).Path
$E30A = Join-Path $ROOT "docs\runs\3.0\3.0a"
$E30B = Join-Path $ROOT "docs\runs\3.0\3.0b"
$PY = if ($env:BB_PY) { $env:BB_PY } else { Join-Path $env:USERPROFILE "anaconda3\python.exe" }
$SR = Join-Path $ROOT "data\sim_runs"
$R0 = Join-Path $SR "duel_gru_2_2e"
$RUN = if ($DryRun) { "scratch_30c_dryrun" + $DryRunTag } else { "duel_gru_3_0c" }
$R1 = Join-Path $SR $RUN
$LOG = Join-Path $HERE $(if ($DryRun) { "start_dryrun.log" } else { "start.log" })
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }
function MinutesLeft() { [int][math]::Floor(([datetime]::ParseExact($Until, "yyyy-MM-dd HH:mm", $null) - (Get-Date)).TotalMinutes) }

$Minutes = MinutesLeft
Log ("3.0c " + $(if ($DryRun) { "DRY RUN" } else { "START" }) + ": until $Until ($Minutes minutes from now; worked out again just before the launch): it stops after the first save at or past them, counted on the trainer's own clock")
if ($Minutes -lt 60) { Log "under 60 minutes to ${Until}: not started"; exit 1 }
if (-not (Test-Path (Join-Path $ROOT "data"))) { Log "NO data FOLDER IN $ROOT (a worktree?): run it from the main checkout: not started"; exit 1 }
if ((Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*train_duel_rnn*" } | Measure-Object).Count -gt 0) { Log "A TRAINER IS RUNNING: not started"; exit 1 }
$FROM = Join-Path $R0 "keep\policy_end_22e.pt"; $OPT0 = Join-Path $R0 "keep\opt_end_22e.pt"
$C21D = Join-Path $R0 "keep\control_21d.pt"
$JUDGE = Join-Path $SR "judge\judge_v060_wpn.npz"; $ITEMS = Join-Path $ROOT "docs\runs\2.2\2.2b\items_22b.json"
$WS = Join-Path $E30A "win_scale_30a.json"; $LIVE0 = Join-Path $R0 "live.json"; $LSE = Join-Path $R0 "live_settings.env"
$LEGS = Join-Path $SR "legs_30a.npz"; $FST = Join-Path $HERE "finger_stats_30c.json"
$ANC = @(Get-ChildItem (Join-Path $R0 "snapshots") -Filter "anchor_*.pt" | ForEach-Object { $_.FullName })
foreach ($p in @($FROM, $OPT0, $C21D, $JUDGE, $ITEMS, $WS, $LIVE0, $LSE, $LEGS, $FST, (Join-Path $E30B "train.cmd"), (Join-Path $E30B "aim2_env.cmd"), (Join-Path $E30A "conv_test_30a.py"))) { if (-not (Test-Path $p)) { Log "MISSING ${p}: not started"; exit 1 } }
if ($ANC.Count -ne 10) { Log ("2.2e's league: " + $ANC.Count + " anchors in its snapshots\ (10 expected): not started"); exit 1 }
if (Test-Path (Join-Path $R1 "policy.pt")) { Log "$R1 already has a policy.pt: not started (nothing overwritten)"; exit 1 }
$env:QLBOT_ROOT = $ROOT; $env:CUDA_VISIBLE_DEVICES = "-1"; $env:OMP_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"

# the start, the controls and the league: converted (tools/init_30a.py, as for 3.0a and 3.0b) and widened (tools/init_30c.py); the start checked twice
New-Item -ItemType Directory -Force (Join-Path $R1 "snapshots"), (Join-Path $R1 "keep"), (Join-Path $R1 "watch"), (Join-Path $R1 "keep\conv30a") | Out-Null
$K = Join-Path $R1 "keep"; $K30 = Join-Path $K "conv30a"
$ok = 0
& $PY (Join-Path $ROOT "tools\init_30a.py") convert $FROM (Join-Path $K30 "start_30a.pt") --opt-in $OPT0 --opt-out (Join-Path $K30 "opt_start_30a.pt") | ForEach-Object { Log ("start: " + $_) }; $ok = $LASTEXITCODE
if ($ok -eq 0) { & $PY (Join-Path $ROOT "tools\init_30c.py") widen (Join-Path $K30 "start_30a.pt") (Join-Path $R1 "policy.pt") --opt-in (Join-Path $K30 "opt_start_30a.pt") --opt-out (Join-Path $R1 "opt.pt") --stats $FST | ForEach-Object { Log ("start: " + $_) }; $ok = $LASTEXITCODE }
if ($ok -eq 0) { & $PY (Join-Path $ROOT "tools\init_30a.py") convert $FROM (Join-Path $K "control_22e.pt") --fixed | ForEach-Object { Log ("control: " + $_) }; $ok = $LASTEXITCODE }
if ($ok -eq 0) { & $PY (Join-Path $ROOT "tools\init_30a.py") convert $C21D (Join-Path $K "control_21d.pt") --fixed --keep-inputs | ForEach-Object { Log ("long-term control: " + $_) }; $ok = $LASTEXITCODE }
foreach ($a in @($FROM) + $ANC) {
    $nm = if ($a -eq $FROM) { "anchor_22e.pt" } else { Split-Path -Leaf $a }
    if ($ok -eq 0) { & $PY (Join-Path $ROOT "tools\init_30a.py") convert $a (Join-Path $K30 $nm) --fixed | ForEach-Object { Log ("league: " + $_) }; $ok = $LASTEXITCODE }
    if ($ok -eq 0) { & $PY (Join-Path $ROOT "tools\init_30c.py") widen (Join-Path $K30 $nm) (Join-Path $R1 ("snapshots\" + $nm)) --stats $FST | ForEach-Object { Log ("league: " + $_) }; $ok = $LASTEXITCODE }
}
if ($ok -eq 0) {
    $IDD = Join-Path $SR ("scratch_30c_startident" + $(if ($DryRun) { "_dry" + $DryRunTag } else { "" }))
    & $PY (Join-Path $E30A "conv_test_30a.py") $FROM (Join-Path $R1 "policy.pt") $IDD --maps hektik --frames 1000 | Select-Object -Last 4 | ForEach-Object { Log ("ident: " + $_) }
    $t_ = @(& $PY (Join-Path $E30A "conv_table_30a.py") $IDD | ForEach-Object { "$_" }); $t_ | ForEach-Object { Log ("ident: " + $_) }
    $m_ = [regex]::Match(($t_ -join " "), 'max probability difference ([0-9.eE+-]+);')
    if (-not $m_.Success) { Log "THE CONVERSION'S IDENTITY TABLE WAS NOT MADE (no 'max probability difference' line): not started"; exit 1 }
    $mx = [double]$m_.Groups[1].Value
    if ($mx -gt 1e-4) { Log ("THE START DOES NOT ANSWER AS 2.2e's END (max probability difference " + $mx + " over 1e-4)"); $ok = 1 }
    else { Log ("the start answers as 2.2e's end: largest action-probability difference " + $mx + " (1e-4 the limit)") }
}
if ($ok -eq 0) {
    $IDW = Join-Path $SR ("scratch_30c_widenident" + $(if ($DryRun) { "_dry" + $DryRunTag } else { "" }))
    & $PY (Join-Path $HERE "widen_test_30c.py") (Join-Path $K30 "start_30a.pt") (Join-Path $R1 "policy.pt") $IDW --maps hektik --frames 1000 | ForEach-Object { Log ("widen: " + $_) }
    if ($LASTEXITCODE -ne 0) { Log "THE WIDENED START DOES NOT PLAY AS THE 30a-CONVERTED START (widen_test_30c.py): not started"; $ok = 1 }
}
Remove-Item Env:\CUDA_VISIBLE_DEVICES; Remove-Item Env:\OMP_NUM_THREADS
if ($ok -ne 0) { Log "THE START, THE CONTROLS OR THE LEAGUE WERE NOT MADE OR DO NOT ANSWER AS THEIR ORIGINALS: not started"; exit 1 }
Copy-Item (Join-Path $R1 "policy.pt") (Join-Path $K "policy_start_30c.pt"); Copy-Item (Join-Path $R1 "opt.pt") (Join-Path $K "opt_start_30c.pt")
Copy-Item $LSE (Join-Path $R1 "live_settings.env")

# the command, its checks
$WARM = (& $PY -c "import torch, sys; print('{:.2f}'.format(float(torch.load(sys.argv[1], weights_only=False, map_location='cpu')['minutes'])))" (Join-Path $R1 "policy.pt") 2>$null | Select-Object -Last 1).Trim()
$ki = & $PY -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['k_items'] >= 1 and d['k_fight'] >= 1; print('{:.4g} {:.4g}'.format(d['k_items'], d['k_fight']))" $WS
if ($LASTEXITCODE -ne 0) { Log "win_scale_30a.json unreadable or a scale under 1: not started"; exit 1 }
$KI, $KF = $ki.Trim().Split(" ")
$Minutes = MinutesLeft
& $PY (Join-Path $HERE "make_files.py") $Minutes --warm-start $WARM --win-scale-items $KI --win-scale-fight $KF | ForEach-Object { Log ("train.cmd: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed: not started"; exit 1 }
$CMD = Join-Path $HERE "train.cmd"
# Allowed differences from 3.0b's command, each one an item of the brief (BUILD.md "The command"):
#   --run --minutes --max-updates      the run's name; the minutes to -Until (decision 9); 1000, not the stop
#   --env                              duel_env_ffa30c: list 30c (the finger inputs, item 2)
#   --key-sets                         a locked finger records no choice (item 2)
#   --ent-heads                        the width bonus on turn and pitch 0 (item 5; no live dial: from update 0)
#   --brain-human, -mix, -w, -open, -start, -lanes   the people's pack out, --brain-human-w 0 (item 5)
#   HAND6_ON HAND6 HAND6_FC HAND7_AVG HAND6_STAGES   aim6 / aim7 out: 2.4i's hand (item 1)
#   HB_CODIR                           aim_1.0's hand: 0 at the start, 1 on the ramp (item 1)
#   MOTOR_NOISE MOTOR_BASE             aim_1.0's hand noise 0.05 / 0.015, from update 0 (item 1; not live numbers)
#   FIRE_HOLD                          the fire finger's hold 4 frames, 100 ms (item 2)
#   FINGER_IN KEY_SETS                 the finger inputs; the key outputs' sets for --key-sets (item 2)
#   OWN_PROJ_VIEW DODGE_SEEN           the two repairs (item 3)
#   GAME_P PRO_START_P FIGHT_START_P MIX_FIRST   75 / 25 by time, no fight starts (item 4)
#   PRO_WAYS RULE_WALK                 the pros' ways out of the routes, and the switch that does nothing without them (item 6)
$ALLOW = "--run,--minutes,--max-updates,--env,--key-sets,--ent-heads,--brain-human,--brain-human-mix,--brain-human-w,--brain-human-open,--brain-human-start,--brain-human-lanes," +
         "HAND6_ON,HAND6,HAND6_FC,HAND7_AVG,HAND6_STAGES,HB_CODIR,MOTOR_NOISE,MOTOR_BASE,FIRE_HOLD,FINGER_IN,KEY_SETS,OWN_PROJ_VIEW,DODGE_SEEN,GAME_P,PRO_START_P,FIGHT_START_P,MIX_FIRST,PRO_WAYS,RULE_WALK"
& $PY (Join-Path $ROOT "tools\run\check_settings.py") $CMD --ref (Join-Path $E30B "train.cmd") "--allow=$ALLOW" | ForEach-Object { Log $_ }
if ($LASTEXITCODE -ne 0) { Log "SETTINGS CHECK FAILED (the training command against 3.0b's): not started"; exit 1 }

# the round mix (item 4): 75 / 25 by time, no plain rounds, no fight starts, MIX_FIRST; the simulator's own shares under the command, and the trainer's check of them
$MIX = @(& $PY (Join-Path $HERE "mix_30c.py") $CMD 2>$null | Select-Object -Last 1)
$mixOk = $LASTEXITCODE
$MIX | ForEach-Object { Log ("round mix: " + $_) }
if ($mixOk -ne 0) { Log "THE ROUND MIX IS NOT 3.0c's (or could not be read): not started"; exit 1 }

# the start's live.json (the ramp at clock 0); the ramp's held values (clock 25) for the checks' settings
if (-not $DryRun) { & $PY (Join-Path $ROOT "tools\run\backup.py") | ForEach-Object { Log $_ } }
& $PY (Join-Path $HERE "start_live.py") $LIVE0 (Join-Path $R1 "live.json") | ForEach-Object { Log ("live.json: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "live.json not made from 2.2e's last live.json: not started"; exit 1 }
& $PY (Join-Path $HERE "start_live.py") $LIVE0 (Join-Path $R1 "live_checks.json") --clock 25 | ForEach-Object { Log ("the checks' live values: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "the checks' live values not made: not started"; exit 1 }

# the checks' settings: training's (the command and the ramp's held values), built and verified on a save of the run
$CA = @(& $PY (Join-Path $ROOT "tools\run\checks_arena.py") build $CMD (Join-Path $R1 "live_checks.json") --out (Join-Path $R1 "checks_arena_30c.cmd") | ForEach-Object { "$_" }); $caOk = $LASTEXITCODE
if ($caOk -ne 0) { $CA | ForEach-Object { Log ("the checks' settings: " + $_) }; Log "THE CHECKS' SETTINGS COULD NOT BE BUILT: not started"; exit 1 }
$PANEL = $CA[-1].Trim()
Log ("the checks' settings: " + $CA[-2] + " (PANEL_SETS; written to " + (Join-Path $R1 "checks_arena_30c.cmd") + ")")
& $PY (Join-Path $HERE "verify_save_30c.py") $CMD (Join-Path $R1 "live_checks.json") (Join-Path $K "verify_env_30c.pt") | ForEach-Object { Log ("the checks' verify: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "the save's env_vars for the verify not made: not started"; exit 1 }
& $PY (Join-Path $ROOT "tools\run\checks_arena.py") verify $CMD (Join-Path $R1 "live_checks.json") (Join-Path $K "verify_env_30c.pt") --panel-sets $PANEL | ForEach-Object { Log ("the checks' verify: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE CHECKS DO NOT PLAY TRAINING'S SETTINGS (verify): not started"; exit 1 }

# the command's start values must be the live file's; the trainer must accept it and every file the ramp writes
& $PY (Join-Path $HERE "start_values.py") $CMD (Join-Path $R1 "live.json") | Where-Object { $_ -notmatch "^ok" } | ForEach-Object { Log ("start values: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE COMMAND'S START VALUES ARE NOT THE LIVE FILE'S: not started"; exit 1 }
& $PY (Join-Path $HERE "accept_30c.py") (Join-Path $R1 "live.json") $CMD | Select-Object -Last 3 | ForEach-Object { Log ("live accept: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "THE TRAINER WOULD REFUSE live.json (or a file the ramp may write): not started"; exit 1 }
Log ("from " + $FROM + " converted (list 30a, 61/35 steps closed) and widened (list 30c, the finger inputs at zero weight; optimizer carried, --lr-warm 60 from minute " + $WARM + "); the league in snapshots\ (2.2e's 10 anchors and its end, the same); the win scales " + $KI + " / " + $KF + " (3.0a's, no pay changed)")
if ($DryRun) { Log "DRY RUN: every check passed and every file is made in $R1; the backup, the trainer, the watcher, the ramp and the logger NOT started. The start command: powershell -ExecutionPolicy Bypass -File docs\runs\3.0\3.0c\start.ps1 -Until `"$Until`""; exit 0 }

# the stop: the minutes to -Until once more, just before the launch (only --minutes changes; the settings check allows it)
$Minutes = MinutesLeft
& $PY (Join-Path $HERE "make_files.py") $Minutes --warm-start $WARM --win-scale-items $KI --win-scale-fight $KF | ForEach-Object { Log ("train.cmd at the launch: " + $_) }
if ($LASTEXITCODE -ne 0) { Log "make_files failed at the launch: not started"; exit 1 }
$t = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $CMD -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru
Log ("trainer started: cmd " + $t.Id + ", --minutes " + $Minutes + " (to " + $Until + " on the trainer's own clock), --max-updates 1000 (not the stop)")
$ST = Join-Path $R1 "live_status.json"; $t0 = Get-Date
while (-not (Test-Path $ST) -and -not $t.HasExited -and ((Get-Date) - $t0).TotalMinutes -lt 20) { Start-Sleep 5 }
$st = if (Test-Path $ST) { Get-Content $ST -Raw | ConvertFrom-Json } else { $null }
if ($null -eq $st -or $st.status -ne "applied") { Log ("THE TRAINER DID NOT APPLY live.json: the watcher, the ramp and the logger not started; see " + $RUN + ".log"); exit 1 }
Log ("live.json applied by the trainer before its first rollout (" + $st.time + ")")
$WD = Join-Path $R1 "watch"
$env:CTRL_PREV = (Join-Path $K "control_22e.pt"); $env:CTRL_PREV_LABEL = "the control (2.2e's end, converted, in 3.0c's game)"
$env:CTRL_REF = (Join-Path $K "control_21d.pt"); $env:CTRL_REF_LABEL = "2.1d's end (the long-term control)"
$env:PANEL_SETS = $PANEL; $env:LEGS_NET = $LEGS
$env:CHECK_DELAYS = "100,175"; $env:CHECK_ALARMS = "1"; $env:CHECK_SEATS30 = "1"; $env:CHECK_VIEW = "1"; $env:CHECK_30C = "1"   # (both seats' readouts; 3.0c's lines)
Remove-Item Env:\CTRL_TABLE -ErrorAction SilentlyContinue
$env:PANEL_RUN = $RUN; $env:PANEL_CTRL = $env:CTRL_PREV; $env:CHECK_RULE = "0"
$env:CHECK_GAMES = "20"                                               # 200 games a check (never changed: owner 11-24)
$env:CHECK_AT = (1..50 | ForEach-Object { $_ * 20 }) -join ","        # every 20 updates (a bound never reached)
$env:CHECK_REF_AT = (1..12 | ForEach-Object { $_ * 80 }) -join ","    # every fourth also against 2.1d's end
$env:CHECK_END = "1"; $env:CHECK_CYPHER = "1"
$CHK = [IntPtr]0x3C3C
$env:CHECK_BATCH = "4"; $env:PANEL_PAR = "2"; $env:PANEL_PAR_BUSY = "1"
$w = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\watch.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "watch_stdout.log") -RedirectStandardError (Join-Path $WD "watch_stderr.log")
$w.ProcessorAffinity = $CHK
Start-Sleep 5
$r = Start-Process -FilePath $PY -ArgumentList (Join-Path $HERE "ramp_30c.py"), $RUN -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "ramp_stdout.log") -RedirectStandardError (Join-Path $WD "ramp_stderr.log")
$r.ProcessorAffinity = $CHK
$s = Start-Process -FilePath $PY -ArgumentList (Join-Path $ROOT "tools\run\selfplay_loop.py"), $RUN, "--every", "40", "--games", "5", "--par", "1" -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $WD "selfplay_stdout.log") -RedirectStandardError (Join-Path $WD "selfplay_stderr.log")
$s.ProcessorAffinity = $CHK
Log ("watcher " + $w.Id + " (checks every 20, every fourth also against 2.1d's end, and the end) | ramp " + $r.Id + " (ramp_30c.py: 0 -> 25, then held) | self-play logger " + $s.Id + " | all on 0x3C3C")

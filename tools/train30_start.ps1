# Starts a run of 3.0c's trainer (teacher/train/trainer30.py, W-045). RUNS ONLY ON THE OWNER'S WORD (CLAUDE.md rule 17).
# Usage (PowerShell, from the checkout that holds data\):
#   powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run <run> [-DryRun] [-Resume]
# The run's own file: docs\runs\<run>\run.toml (its name, its start save folder, its most updates, its stop time, its schedules).
# teacher\train\start30.py does every check and makes the run folder (<runs_dir>\<name>, outside git): it refuses a wrong interpreter,
# a settings file or run file that does not load, a run folder that already holds a policy.pt, a missing start, a missing module of
# the network, missing checks. -DryRun: every check, and what a start would do (the copies, the command, the cores) is printed;
# nothing is copied and nothing starts. The log of this script: docs\runs\<run>\start.log (start_dryrun.log for a dry run).
# -Resume: a run stopped by tools\train30_stop.ps1 continues in its own folder from its last save (start30.py --resume: nothing copied,
# the save's run-update is the clock); its trainer and reaper are launched as at a start.
# The trainer is launched hidden (no window: a hidden cmd that starts python on the settings' cores, trainer_cpu_mask), its own output
# to <run folder>\trainer.log; its workers are its children, on the same cores, with no window of their own.
# -RunFile <path> -LogFile <path> (tools\run\prestart.py's two-update test): another run file than docs\runs\<run>\run.toml, and this
# script's log there; every check and every step as for the run's own file.
param([Parameter(Mandatory = $true)][string]$Run, [switch]$DryRun, [switch]$Resume, [string]$RunFile = "", [string]$LogFile = "")
$ErrorActionPreference = "Stop"
$ROOT = (Resolve-Path (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..")).Path
$RF = Join-Path $ROOT ("docs\runs\" + $Run + "\run.toml")
if ($RunFile -ne "") { $RF = [System.IO.Path]::GetFullPath($RunFile) }
$LOG = Join-Path $ROOT ("docs\runs\" + $Run + "\" + $(if ($DryRun) { "start_dryrun.log" } else { "start.log" }))
if ($LogFile -ne "") { $LOG = [System.IO.Path]::GetFullPath($LogFile) }
function Log($m) { $l = (Get-Date -Format "MM-dd HH:mm:ss ") + $m; Add-Content -Path $LOG -Value $l; $l }
$PYI = (Get-Content (Join-Path $ROOT "settings\interpreter.toml") | Where-Object { $_ -match '^python\s*=' })
$PYW_ = (Get-Content (Join-Path $ROOT "settings\interpreter.toml") | Where-Object { $_ -match '^\s*windows\s*=\s*"([^"]+)"' } | Select-Object -First 1)
if ($null -eq $PYW_) { "settings\interpreter.toml names no interpreter ([where] windows): not started"; exit 1 }
$PY = Join-Path $env:USERPROFILE (([regex]::Match($PYW_, '"([^"]+)"')).Groups[1].Value -replace '/', '\')   # (the pinned interpreter: settings\interpreter.toml)
if ($env:QLBOT2_PY) { $PY = $env:QLBOT2_PY }                  # (another machine's Python 3.12.7, e.g. .venv\Scripts\python.exe: start30.py still checks its versions)
if (-not (Test-Path $PY)) { "THE PINNED INTERPRETER IS NOT AT $PY (settings\interpreter.toml [where]): not started"; exit 1 }
if (-not (Test-Path $RF)) { "NO RUN FILE $RF : not started"; exit 1 }
Log ("3.0c's trainer, run " + $Run + $(if ($DryRun) { ": DRY RUN" } else { ": START" }) + $(if ($Resume) { " (RESUME)" } else { "" }) + $(if ($RunFile -ne "") { ", run file " + $RF } else { "" }) + " (" + $PYI + ")")
$busy = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like "*trainer30.py*" -and $_.Name -like "python*" })
if ($busy.Count -gt 0) { Log ("A TRAINER IS RUNNING (pid " + (($busy | ForEach-Object { $_.ProcessId }) -join ", ") + "): not started"); exit 1 }
$args_ = @((Join-Path $ROOT "teacher\train\start30.py"), $RF) + $(if ($DryRun) { @("--dry-run") } else { @() }) + $(if ($Resume) { @("--resume") } else { @() })
$out = @(& $PY @args_ 2>&1 | ForEach-Object { "$_" })
$ok = $LASTEXITCODE
$out | ForEach-Object { Log ("start30: " + $_) } | Out-Null
$out | ForEach-Object { $_ }
if ($ok -ne 0) { Log "REFUSED by start30.py: not started"; exit 1 }
$CMD = ($out | Where-Object { $_ -like "COMMAND *" } | Select-Object -Last 1).Substring(8)
$MASK = ($out | Where-Object { $_ -like "MASK *" } | Select-Object -Last 1).Substring(5)
$TLOG = ($out | Where-Object { $_ -like "LOG *" } | Select-Object -Last 1).Substring(4)
$LINE = 'start "" /b /wait /affinity ' + $MASK + ' ' + $CMD + ' >> "' + $TLOG + '" 2>&1'
if ($DryRun) { Log ("DRY RUN: every check passed; a start would run, hidden: cmd.exe /c " + $LINE); exit 0 }
$t = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", $LINE -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru
Log ("trainer started: cmd " + $t.Id + " (hidden), cores " + $MASK + ", log " + $TLOG)
# (3.0d, CLAUDE.md "run helpers end with the run") the reaper beside the trainer, hidden (pythonw: no console): it waits for the trainer,
# lets the run's checks (the end check) finish, then stops whatever still names the run's folder (tools\run\reaper.py)
$tp = $null
for ($i = 0; $i -lt 60 -and $null -eq $tp; $i++) {
    Start-Sleep -Seconds 1
    $tp = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -like "python*" -and $_.CommandLine -like "*trainer30.py*" -and $_.CommandLine -like ("*" + $RF + "*") }) | Select-Object -First 1
}
if ($null -eq $tp) { Log "THE TRAINER'S PROCESS WAS NOT FOUND within 60 s: no reaper started (stop its helpers by hand when it ends)"; exit 1 }
$PYW = Join-Path (Split-Path -Parent $PY) "pythonw.exe"
$RUNDIR = Split-Path -Parent $TLOG
$rp = Start-Process -FilePath $PYW -ArgumentList @((Join-Path $ROOT "tools\run\reaper.py"), ('"' + $RUNDIR + '"'), "--trainer-pid", $tp.ProcessId) -WorkingDirectory $ROOT -WindowStyle Hidden -PassThru
Log ("reaper started: " + $rp.Id + " (pythonw, hidden), watching trainer " + $tp.ProcessId + "; its log " + (Join-Path $RUNDIR "watch\reaper.log"))

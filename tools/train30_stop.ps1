# Stops a run of 3.0c's trainer (W-045). ONLY ON THE OWNER'S WORD (CLAUDE.md rule 18: a run is never stopped otherwise).
# Usage: powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run <run> [-DryRun]
# Each process is matched by its own command line: the trainer is the python whose command line holds teacher\train\trainer30.py and
# this run's docs\runs\<run>\run.toml; its workers are the python processes whose parent is the trainer, except the run's checks
# (checks.trainer_entry, also the trainer's children: they finish, under the reaper's grace); the hidden cmd that launched it
# is the trainer's parent. -DryRun: what would be stopped is printed, nothing is stopped. Nothing else is touched.
param([Parameter(Mandatory = $true)][string]$Run, [switch]$DryRun)
$ErrorActionPreference = "Stop"
$ROOT = (Resolve-Path (Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "..")).Path
$RF = "docs\runs\" + $Run + "\run.toml"
$all = @(Get-CimInstance Win32_Process)
$tr = @($all | Where-Object { $_.Name -like "python*" -and $_.CommandLine -like "*trainer30.py*" -and $_.CommandLine -like ("*" + $RF + "*") })
if ($tr.Count -eq 0) { "no trainer of run $Run is running"; exit 0 }
foreach ($t in $tr) {
    $kids = @($all | Where-Object { $_.ParentProcessId -eq $t.ProcessId -and $_.Name -like "python*" -and $_.CommandLine -notlike "*checks.trainer_entry*" })
    $chk = @($all | Where-Object { $_.ParentProcessId -eq $t.ProcessId -and $_.CommandLine -like "*checks.trainer_entry*" })   # (the run's checks are the trainer's children too: left to finish, the reaper gives them their grace)
    $par = @($all | Where-Object { $_.ProcessId -eq $t.ParentProcessId -and $_.Name -eq "cmd.exe" -and $_.CommandLine -like "*trainer30.py*" })
    $line = "trainer " + $t.ProcessId + "; workers " + (($kids | ForEach-Object { $_.ProcessId }) -join ", ") + "; launcher " + (($par | ForEach-Object { $_.ProcessId }) -join ", ") + "; checks left to finish " + (($chk | ForEach-Object { $_.ProcessId }) -join ", ")
    if ($DryRun) { "DRY RUN, would stop: " + $line; continue }
    foreach ($p in @($t) + $kids + $par) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    "stopped: " + $line
}

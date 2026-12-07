# Proof 5a: every job records the teacher's act() calls here (teacher_record.py) and replays them through the first repository's own
# player (ref_replay.py, a process of its own). At most 4 processes at once (each pins itself to cores 14 to 17, below-normal priority),
# every window hidden. Arguments: the folders (no user path in git).
param([Parameter(Mandatory=$true)][string]$Keep, [Parameter(Mandatory=$true)][string]$Data, [Parameter(Mandatory=$true)][string]$Out,
      [Parameter(Mandatory=$true)][string]$Ref, [string]$Python = "python", [string[]]$Only = @(), [string[]]$RefOnly = @())
# -Only: run only these jobs (by name); -RefOnly: for these jobs the recording exists, run only the reference's replay
$env:PYTHONDONTWRITEBYTECODE = '1'; $env:OPENBLAS_NUM_THREADS = '1'
$env:QLBOT2_DATA = (Join-Path $Data 'game'); $env:QLBOT2_QSIM = (Join-Path $Data 'carry\qsim.dll')
$W = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$zones = Join-Path $Data 'game\repo\sim\zones'
$end = Join-Path $Keep 'policy_end_30c.pt'; $ctl = Join-Path $Keep 'control_22e.pt'
New-Item -ItemType Directory -Force $Out | Out-Null
$jobs = @()
foreach ($m in 'aerowalk','battleforged','bloodrun','campgrounds','cure','furiousheights','hektik','lostworld','sinister','toxicity') {
  $r = Join-Path $Data "carry\rec\n_$m.npz"
  $jobs += ,@("rec_end_$m", @('--save-a', $end, '--save-b', $end, '--recording', $r))
  $jobs += ,@("rec_ctl_$m", @('--save-a', $ctl, '--save-b', $ctl, '--recording', $r))
}
foreach ($m in 'bloodrun','hektik') {
  $r = Join-Path $Data "carry\rec_whole\w_$m.npz"
  $jobs += ,@("whole_end_$m", @('--save-a', $end, '--save-b', $end, '--recording', $r, '--frames', '3000'))
  $jobs += ,@("whole_ctl_$m", @('--save-a', $ctl, '--save-b', $ctl, '--recording', $r, '--frames', '3000'))
}
foreach ($g in @(@('game_end_end','bloodrun',$end,$end), @('game_ctl_ctl','campgrounds',$ctl,$ctl), @('game_end_ctl','hektik',$end,$ctl))) {
  $jobs += ,@($g[0], @('--save-a', $g[2], '--save-b', $g[3], '--game', $g[1], '--matches', '4', '--seed', '100', '--frames', '3000'))
}
$run = @()
if ($Only.Count -gt 0) { $jobs = @($jobs | Where-Object { $Only -contains $_[0] }) }
foreach ($j in $jobs) {
  while (@($run | Where-Object { -not $_.HasExited }).Count -ge 4) { Start-Sleep -Seconds 5 }
  $name = $j[0]; $npz = Join-Path $Out "$name.npz"; $rep = Join-Path $Out "$name.json"
  $a1 = @('teacher\proof\teacher_record.py', '--zones', $zones, '--out', $npz) + $j[1]
  $refc = "`"$Python`" teacher\proof\ref_replay.py --ref `"$Ref`" `"$npz`" --out `"$rep`" > `"$Out\$name.ref.log`" 2>&1"
  $cmd = "`"$Python`" " + (($a1 | ForEach-Object { "`"$_`"" }) -join ' ') + " > `"$Out\$name.record.log`" 2>&1 && " + $refc
  if ($RefOnly -contains $name) { $cmd = $refc }
  $run += Start-Process -FilePath cmd.exe -ArgumentList '/c', "`"$cmd`"" -WorkingDirectory $W -WindowStyle Hidden -PassThru
}
$run | Wait-Process
"done"

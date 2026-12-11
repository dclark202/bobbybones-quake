# 3.0d: how to start and stop it

Only on the owner's word (CLAUDE.md rule 17); stopped only on his word (rule 18). From the main checkout on `main`, the one that
holds `data\` (the repository's root), in PowerShell.

## The shell

Nothing to set. The game's data folder and its engine are the settings loader's defaults (`settings/__init__.py`): `data\game` and
`data\game\qsim.dll` at the repository's root. `QLBOT2_DATA` and `QLBOT2_QSIM` override them only when set; leave them unset.

## Before the start

1. On the day of the start, in `docs\runs\3.0d\run.toml`, set `until` to the start time plus 12 hours, as `"YYYY-MM-DD HH:MM"` (local time). The file's
   placeholder is in the past, and the start script refuses a stop time less than an hour away, so the run cannot start without it.
   The run stops at 100 updates or at that time, whichever comes first.
2. The dry run (every check; nothing is copied or started):

       powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0d -DryRun

   Its log: `docs\runs\3.0d\start_dryrun.log`. It must end with `DRY RUN: every check passed`.

## The start

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0d

What it does: `teacher\train\start30.py` checks again and copies the start folder `data\runs\start_30d_from_30c` (policy.pt, opt.pt,
metrics.jsonl, snapshots\) into `data\runs\duel_gru_3_0d`, writes `checks.json` and `start.json` there; the trainer starts hidden on the
settings' cores (`trainer_cpu_mask`), its log `data\runs\duel_gru_3_0d\trainer.log`; then `tools\run\reaper.py` starts hidden (pythonw)
beside it, watching the trainer's process. When the trainer ends, the reaper gives the run's checks (the end check) up to 150 minutes
to finish and then stops anything left that names the run's folder (its log: `data\runs\duel_gru_3_0d\watch\reaper.log`).
The script's log: `docs\runs\3.0d\start.log`.

The start folder (made by `teacher\train\make_start_30d.py` from 3.0c's end, `data\runs\start_30c_end`, which is not changed): every
save in it reads input list 30d (the run's one list). `policy.pt` is 3.0c's end converted, with 3.0d's player block (the settings file's);
`control_30c_end.pt` and every league file in `snapshots\` are converted with 3.0c's block (the values they played in 3.0c's game).

The run's values: the settings file `settings\train30.toml` (3.0c's), with `run.toml`'s `[settings]` (the part on, cost 0.01, the item
picker not held) and its two schedules (the dice memory 0 to 127 ms over updates 0 to 25; the item picker's fight pay 0 to 1 over
updates 0 to 10). The holding places out and every other per-player value of his seats: `settings\game.toml`'s `[player]` block. Each
league file's seats play under its own saved block. The trainer prints every value at its start (`3.0d: ...` line).

## The stop

    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0d -DryRun     # what would be stopped
    powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run 3.0d             # stops the trainer, its workers, its launcher

The reaper then ends the rest as above.

## Continuing a stopped run

    powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run 3.0d -Resume

The trainer saves `policy.pt` and `opt.pt` after every update's record, each written whole and then put in place, so a stop loses at
most the update in flight. `-Resume` copies nothing: the trainer continues in `data\runs\duel_gru_3_0d` from its save, at the save's
run-update (`run_updates` in `policy.pt`; `teacher\train\settings30.py` run_clock), the schedules at that run-update's values, the
optimisers from the save. The records are the save's count, or one more when the stop came between an update's record and its save
(that update is played again under the same run-update, and the trainer says so); anything else is refused. In a record, `update`
and `steps` are the process's own counts and `run_update` is the run's; `minutes` continue from the save. The games and the fight
part's in-game state start fresh; the league is read again from `snapshots\`.

## The checks

Every 20 updates and at the end: 200 games on the ten maps against 3.0c's end (`data\runs\start_30d_from_30c\control_30c_end.pt`,
label `control_30c_end`), the one control. Both sides play through the checks' one player (`checks\torch_seats.py`: torch_policy's
network and the rollout's own draw, `teacher\train\draw30.py`), each side's seats under its own save's whole player block; every
game on the CPU, one thread a game process, 8 at a time (`checks\torch_seats.py` device(): measured faster than the card for this
shape). Results: `data\runs\duel_gru_3_0d\checks\`.
